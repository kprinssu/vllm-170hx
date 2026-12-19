# SPDX-License-Identifier: Apache-2.0
"""The packed PP hop (``VLLM_PP_PACKED_HOP``) as a ``PPTransport``.

Upstream 126c8ed796 / ca91696c6b made every PP hop go through a
``PPTransport`` and removed the worker's inline NCCL send/recv, which is
where ``worker_hooks.hop_send`` / ``hop_recv`` used to hook in. This wraps
the same ``PackedHop`` (one flat device transfer per hop; with
``VLLM_PP_HOP_NO_METADATA`` no per-step metadata when every stage knows the
row count) behind the transport interface. ``create_pp_transport`` uses it
wherever it would pick NCCL; the worker passes ``rows_hint`` to transports
that set ``accepts_rows_hint``.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed.pp_transport import (
    AsyncIntermediateTensors,
    IntermediateTensorSpec,
    NcclTransport,
    check_intermediate_tensors,
)
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)


class PackedHopTransport(NcclTransport):
    accepts_rows_hint = True

    def __init__(
        self,
        pp_group: "GroupCoordinator",
        recv_specs: dict[str, IntermediateTensorSpec],
        persistent: IntermediateTensors | None,
    ) -> None:
        super().__init__(pp_group, recv_specs)
        from vllm_sm80.worker.pp_hop import HopLayout, PackedHop

        self.recv_specs = recv_specs
        self.hop = PackedHop(pp_group, no_metadata=envs.VLLM_PP_HOP_NO_METADATA)
        self.layout = (
            None if persistent is None else HopLayout.from_tensors(persistent.tensors)
        )
        self.device = torch.device("cuda", torch.accelerator.current_device_index())

    def send(
        self,
        tensors: dict,
        pp_group: "GroupCoordinator",
        rows_hint: int | None = None,
    ) -> None:
        check_intermediate_tensors(tensors, self.send_specs)
        self.send_work = [h for h in self.hop.send(tensors, rows_hint) if h is not None]

    def recv(
        self, pp_group: "GroupCoordinator", rows_hint: int | None = None
    ) -> IntermediateTensors:
        assert self.layout is not None
        tensors, handles = self.hop.recv(self.layout, rows_hint, device=self.device)
        return AsyncIntermediateTensors(
            tensors,
            comm_handles=handles,
            comm_postprocess=[
                partial(check_intermediate_tensors, tensors, self.recv_specs)
            ],
        )


def maybe_create(
    pp_group: "GroupCoordinator",
    specs: dict[str, IntermediateTensorSpec],
    persistent: IntermediateTensors | None,
) -> PackedHopTransport | None:
    """The packed hop in place of NCCL, when VLLM_PP_PACKED_HOP=1 allows it."""
    if not getattr(envs, "VLLM_PP_PACKED_HOP", False):
        return None
    from vllm.distributed import get_tp_group

    reason = None
    if get_tp_group().world_size > 1:
        reason = "TP > 1 (the default hop slices tensors across TP ranks)"
    elif getattr(pp_group, "use_cpu_custom_send_recv", False):
        reason = "custom CPU send/recv communicator"
    elif any(s.sequence_parallel for s in specs.values()):
        reason = "sequence-parallel intermediate tensors"
    if reason is not None:
        logger.warning_once("VLLM_PP_PACKED_HOP ignored: %s", reason)
        return None
    logger.info_once(
        "PP transport: packed hop (one device transfer per hop%s)",
        ", no per-step metadata" if envs.VLLM_PP_HOP_NO_METADATA else "",
    )
    return PackedHopTransport(pp_group, specs, persistent)
