# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP transport through pinned host memory, for PP stages that are not GPU
peers (P2P disabled or unsupported), where NCCL falls back to its SHM transport.

NCCL's send and receive are a rendezvous: each runs as a kernel that holds SMs
until the peer posts its side, so a stage that finishes early waits for its
neighbour, and the next step's compute waits for that send. Here each receiving
rank owns a POSIX shared-memory region, registered (pinned and mapped) with CUDA
in both processes, holding two flags and `slots` receive slots laid out like its
persistent intermediate tensors. Per stage boundary, step N (slot N % slots):

- sender: once the previous device-to-host copy is done, pack the outputs into a
  device send buffer; on a side stream, wait `empty >= N - slots`, copy the slot
  to host memory and write `full = N`.
- receiver: wait `full >= N`, copy the slot into the persistent tensors and
  write `empty = N`.

The flags are written and waited with stream memory ops on host memory, so no
SM and no CPU thread waits on a transfer, and a sender runs up to `slots` steps
ahead of its receiver. Metadata goes over the CPU group, as in the copy-engine
transport. The last stage's broadcasts stay on NCCL.

`write_flag` without flags issues a system-scope fence, so the slot's bytes
reach host memory before `full`; the receiver's copy is queued after its wait.
"""

import ctypes
import math
import uuid
from collections import deque
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.distributed.pp_transport import (
    BroadcastSpec,
    IntermediateTensorSpec,
    PPBroadcast,
    PPTransport,
    check_intermediate_tensors,
)
from vllm.distributed.pp_transport.copy_engine import (
    CopyEngineUnavailable,
    _ChainSetup,
    _check,
    _CudaCopyEngines,
    _layout,
    _nbytes,
    _views,
)
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)

# Flags at bytes 0 (full) and 64 (empty) of each region, on separate cache
# lines; slots from _SLOT_OFFSET.
_EMPTY_OFFSET = 64
_SLOT_OFFSET = 4096


def _round_up(n: int, to: int) -> int:
    return -(-n // to) * to


class _HostRegion:
    """A POSIX shared-memory region, registered with CUDA in this process."""

    def __init__(self, nbytes: int, name: str | None = None) -> None:
        self.owner = name is None
        self.shm = shared_memory.SharedMemory(
            name=name or f"vllm-pp-{uuid.uuid4().hex}",
            create=self.owner,
            size=nbytes if self.owner else 0,
        )
        self.nbytes = nbytes
        if self.owner:
            # Untracked: the creator unlinks it once every peer has it open.
            from multiprocessing import resource_tracker

            resource_tracker.unregister(self.shm._name, "shared_memory")
        self.host = ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf))
        if self.owner:
            ctypes.memset(self.host, 0, nbytes)
        from cuda.bindings import runtime as cudart

        flags = cudart.cudaHostRegisterPortable | cudart.cudaHostRegisterMapped
        _check(cudart.cudaHostRegister(self.host, nbytes, flags))
        self.registered = True
        self.ptr = int(_check(cudart.cudaHostGetDevicePointer(self.host, 0)))

    @property
    def name(self) -> str:
        return self.shm.name

    def unlink(self) -> None:
        if self.owner:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass

    def release(self) -> None:
        from cuda.bindings import runtime as cudart

        if self.registered:
            cudart.cudaHostUnregister(self.host)
            self.registered = False
        self.unlink()
        try:
            self.shm.close()
        except BufferError:
            # A view of shm.buf is still alive; the mapping goes with the process.
            pass


def _memcpy(dst: int, src: int, nbytes: int, stream: torch.cuda.Stream) -> None:
    from cuda.bindings import runtime as cudart

    kind = cudart.cudaMemcpyKind.cudaMemcpyDefault
    _check(cudart.cudaMemcpyAsync(dst, src, nbytes, kind, stream.cuda_stream))


class HostStagedBroadcast(PPBroadcast):
    """`PPBroadcast` through pinned shared host memory, for the last PP rank's
    per-step broadcasts (sampled tokens, drafts) when stages are not GPU peers.

    Each receiver owns a region with `full` (written by the last rank) and
    `empty` (written by the receiver) and one data slot. Step N:

    - last rank: pack the tensors into a device buffer; per receiver, wait
      `empty >= N - 1`, copy to its host slot and write its `full = N`.
    - receiver: wait `full >= N`, copy the slot out and write `empty = N`.

    All of it is stream work (memory ops and copies): no NCCL call, so posting
    a step's receive costs the CPU almost nothing and no receive kernel spins
    on SMs while it waits.
    """

    def __init__(self, setup: _ChainSetup, specs: dict[str, BroadcastSpec]) -> None:
        """Part of a `HostStagedTransport`'s collective setup."""
        rank, last = setup.pp_group.rank_in_group, setup.pp_group.world_size - 1
        self.is_last = rank == last
        self.layout = _layout(
            {k: torch.empty(n, dtype=d, device="meta") for k, (d, n) in specs.items()}
        )
        nbytes = _SLOT_OFFSET + _round_up(max(_nbytes(self.layout), 1), 4096)
        self.seq = 0

        def allocate() -> str | None:
            if self.is_last:
                return None
            region = _HostRegion(nbytes)
            setup.releases.append(region.release)
            self.region = region
            return region.name

        names = setup.step(allocate)

        def connect() -> None:
            if not self.is_last:
                return
            self.peers = []
            for r in range(last):
                region = _HostRegion(nbytes, name=names[r])
                setup.releases.append(region.release)
                self.peers.append(region)

        setup.step(connect)
        if self.is_last:
            self.send_buf = torch.empty(
                max(_nbytes(self.layout), 1), dtype=torch.uint8, device="cuda"
            )
        else:
            self.region.unlink()

    def send(self, tensors: dict[str, torch.Tensor]) -> None:
        stream = torch.cuda.current_stream()
        self.seq += 1
        numel = {k: t.numel() for k, t in tensors.items()}
        assert all(n <= self.layout[k].max_rows for k, n in numel.items()), numel
        for key, dst in _views(self.send_buf, self.layout, numel).items():
            dst.copy_(tensors[key].reshape(-1))
        src = self.send_buf.data_ptr()
        for peer in self.peers:
            _CudaCopyEngines.wait_flag(stream, peer.ptr + _EMPTY_OFFSET, self.seq - 1)
            for key, n in numel.items():
                if n:
                    r = self.layout[key]
                    _memcpy(
                        peer.ptr + _SLOT_OFFSET + r.offset,
                        src + r.offset,
                        n * r.row_bytes,
                        stream,
                    )
            _CudaCopyEngines.write_flag(stream, peer.ptr, self.seq)

    def recv(self, shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
        stream = torch.cuda.current_stream()
        self.seq += 1
        base = self.region.ptr
        _CudaCopyEngines.wait_flag(stream, base, self.seq)
        out = {}
        for key, shape in shapes.items():
            r = self.layout[key]
            n = math.prod(shape)
            t = torch.empty(shape, dtype=r.dtype, device="cuda")
            if n:
                _memcpy(t.data_ptr(), base + _SLOT_OFFSET + r.offset, n * r.row_bytes, stream)
            out[key] = t
        _CudaCopyEngines.write_flag(stream, base + _EMPTY_OFFSET, self.seq)
        return out


class HostStagedTransport(PPTransport):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        pp_group: "GroupCoordinator",
        persistent: dict[str, torch.Tensor] | None,
        broadcast_specs: dict[str, dict[str, BroadcastSpec]] | None = None,
    ) -> None:
        """Collective over the PP, TP and PCP groups. Raises
        `CopyEngineUnavailable` on every rank alike, with nothing left
        allocated, if the transport is not usable on some rank."""
        self.slots = max(1, envs.VLLM_PP_HOST_STAGED_SLOTS)
        setup = _ChainSetup(pp_group)
        rank = pp_group.rank_in_group
        slots = self.slots

        def allocate_recv() -> tuple[Any, ...]:
            if not setup.one_node:
                raise RuntimeError("the host-staged PP transport needs one node")
            _CudaCopyEngines.check_device(torch.accelerator.current_device_index())
            layout = _layout(persistent) if persistent is not None else {}
            slot_bytes = _round_up(max(_nbytes(layout), 1), 4096)
            if pp_group.is_first_rank:
                return None, layout, slot_bytes
            region = _HostRegion(_SLOT_OFFSET + slots * slot_bytes)
            setup.releases.append(region.release)
            self._recv_region = region
            return region.name, layout, slot_bytes

        ranks = setup.step(allocate_recv)

        def connect() -> None:
            if pp_group.is_last_rank:
                return
            name, _, slot_bytes = ranks[rank + 1]
            region = _HostRegion(_SLOT_OFFSET + slots * slot_bytes, name=name)
            setup.releases.append(region.release)
            self._send_region = region

        setup.step(connect)
        # Every sender has its mapping now: drop the names so nothing leaks.
        if not pp_group.is_first_rank:
            self._recv_region.unlink()

        if not pp_group.is_first_rank:
            assert persistent is not None
            _, layout, slot_bytes = ranks[rank]
            self.src = rank - 1
            self.persistent = persistent
            self.recv_layout = layout
            self.recv_slot_bytes = slot_bytes
            base = self._recv_region.ptr
            self.full = base
            self.empty_out = base + _EMPTY_OFFSET
            self.recv_slots = base + _SLOT_OFFSET
            self.recv_seq = 0
        if not pp_group.is_last_rank:
            _, layout, slot_bytes = ranks[rank + 1]
            region = self._send_region
            self.dst = rank + 1
            self.send_layout = layout
            self.send_slot_bytes = slot_bytes
            # Host staging carries whole tensors (no sequence-parallel split).
            self.send_specs = {
                k: IntermediateTensorSpec(r.dtype, r.row_shape, False)
                for k, r in layout.items()
            }
            self.send_buf = torch.empty(
                _nbytes(layout), dtype=torch.uint8, device="cuda"
            )
            self.peer_full = region.ptr
            self.peer_empty = region.ptr + _EMPTY_OFFSET
            self.send_slots = region.ptr + _SLOT_OFFSET
            self.stream = torch.cuda.Stream()
            self.seq = 0
            self.d2h_done: torch.cuda.Event | None = None
            self.pending: deque[tuple[Any, torch.cuda.Event]] = deque()
        self.broadcasts: dict[str, PPBroadcast] = {}
        if broadcast_specs and envs.VLLM_PP_HOST_STAGED_BROADCAST:
            self.broadcasts = {
                name: HostStagedBroadcast(setup, specs)
                for name, specs in broadcast_specs.items()
            }
        logger.info_once(
            "PP transport: host-staged (%d slots, broadcasts: %s, %s)",
            slots,
            ", ".join(self.broadcasts) or "NCCL",
            ", ".join(
                f"{k} {r.max_rows}x{r.row_bytes}B" for k, r in ranks[rank][1].items()
            )
            or "first stage",
        )

    def recv(
        self, pp_group: "GroupCoordinator", rows_hint: int | None = None
    ) -> IntermediateTensors:
        """This step's tensors, as views of the persistent tensors. The wait for
        the previous stage and the copy are queued on the current stream when
        `.tensors` is first read.

        `rows_hint`: the step's row count where every stage derives it from the
        scheduler output (as the sm80 packed hop does). Then no metadata crosses
        the CPU group after the first step, so this stage prepares its inputs
        while the previous stage still runs, instead of after it sends."""
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

        self.recv_seq += 1
        seq = self.recv_seq
        if rows_hint is None or seq == 1:
            meta = pp_group.recv_object(src=self.src)
            if meta["seq"] != seq:
                raise RuntimeError(f"PP host-staged: got step {meta['seq']}, expected {seq}")
            rows = meta["rows"]
            if rows_hint is not None and set(rows.values()) != {rows_hint}:
                raise RuntimeError(
                    f"PP host-staged: sender sent {rows}, this stage expected "
                    f"{rows_hint} rows"
                )
        else:
            rows = dict.fromkeys(self.recv_layout, rows_hint)
        slot = self.recv_slots + (seq % self.slots) * self.recv_slot_bytes
        out = {k: self.persistent[k][:n] for k, n in rows.items()}

        def copy_in() -> None:
            stream = torch.cuda.current_stream()
            _CudaCopyEngines.wait_flag(stream, self.full, seq)
            for key, n in rows.items():
                if n:
                    r = self.recv_layout[key]
                    _memcpy(out[key].data_ptr(), slot + r.offset, n * r.row_bytes, stream)
            _CudaCopyEngines.write_flag(stream, self.empty_out, seq)

        return AsyncIntermediateTensors(out, comm_postprocess=[copy_in])

    def send(
        self, tensors: dict, pp_group: "GroupCoordinator", rows_hint: int | None = None
    ) -> None:
        """`rows_hint`: as in `recv`; only the first `rows_hint` rows (the
        scheduled tokens, without CUDA-graph padding) are sent."""
        check_intermediate_tensors(tensors, self.send_specs)
        self.seq += 1
        seq = self.seq
        if rows_hint is None:
            rows = {k: t.shape[0] for k, t in tensors.items()}
        else:
            assert all(t.shape[0] >= rows_hint for t in tensors.values()), rows_hint
            rows = dict.fromkeys(tensors, rows_hint)
        meta_work = None
        if rows_hint is None or seq == 1:
            meta_work = pp_group.isend_object(dict(seq=seq, rows=rows), dst=self.dst)

        # Main stream: pack once the previous device-to-host copy is done.
        main = torch.cuda.current_stream()
        if self.d2h_done is not None:
            main.wait_event(self.d2h_done)
        for key, dst in _views(self.send_buf, self.send_layout, rows).items():
            dst.copy_(tensors[key][: rows[key]])
        packed = torch.cuda.Event()
        packed.record(main)

        # Side stream: copy to the host slot once it is free, then publish.
        self.stream.wait_event(packed)
        _CudaCopyEngines.wait_flag(self.stream, self.peer_empty, max(0, seq - self.slots))
        slot = self.send_slots + (seq % self.slots) * self.send_slot_bytes
        src = self.send_buf.data_ptr()
        for key, n in rows.items():
            if n:
                r = self.send_layout[key]
                _memcpy(slot + r.offset, src + r.offset, n * r.row_bytes, self.stream)
        _CudaCopyEngines.write_flag(self.stream, self.peer_full, seq)
        self.d2h_done = torch.cuda.Event()
        self.d2h_done.record(self.stream)

        # gloo sends complete only in wait(), which blocks until the peer
        # receives. Step k + slots's copy waited for empty >= k, so once it is
        # done step k was received and its metadata send can be reaped. Each
        # entry is (metadata send or None, that step's copy-done event).
        self.pending.append((meta_work, self.d2h_done))
        while len(self.pending) > self.slots and self.pending[self.slots][1].query():
            work = self.pending.popleft()[0]
            if work is not None:
                work.wait()


def create(
    vllm_config, pp_group, persistent, broadcast_specs=None
) -> HostStagedTransport:
    try:
        return HostStagedTransport(vllm_config, pp_group, persistent, broadcast_specs)
    except CopyEngineUnavailable:
        raise
    except Exception as e:  # pragma: no cover - setup is collective above
        raise CopyEngineUnavailable(f"host-staged PP transport: {e!r}") from e


__all__ = ["HostStagedBroadcast", "HostStagedTransport", "create"]
