# From lulakien/qwen4-35b-a3b-2x3090 (Apache-2.0), commit 40e5cb2, patches/hcfuse/hcfuse.py. On this fork the int8
# weights are a decode-only copy next to the bf16 HC weights (QWEN4_HCFUSE=1, hyperconnection.py); CFG re-tuned for the CMP 170HX.
"""Fused HyperConnection mix for decode / spec-verify token counts (1 <= M <= 16) on sm_86, int8 (w8dense) weights.

Replaces the 4 kernels after the (combine+)RMSNorm of GatedResidual.mix / combine_and_mix:
    down+inject GEMV (int8 [272, 8192], per-channel scale) -> hc_silu -> up GEMV (int8 [8192, 256]) -> hc_gate_mix
with one launch (MODE 0; MODE 1 + 2 = the same work as two launches, kept as a cross-check):

  down role (CTAs 0 .. G1-1, G1 = NT * SPLIT): split-K int8 GEMV. Each CTA stores an fp32 partial [M, BN] and bumps
      its tile's arrival counter; the last CTA of a tile sums the partials in split order s = 0..SPLIT-1, applies the
      per-channel scale and rounds to bf16 (= the GEMV output the stock chain materializes), then writes silu(v / HC)
      for the low-rank columns (= hc_silu) and v for the injection columns, resets the tile counter and bumps the
      "tiles done" counter (release).
  up role (CTAs G1 .. G1+G2-1, G2 = H / BH): owns BH hidden columns for all 4 streams. Issues its int8 up-weight
      rows [4 x BH, R], scales and xn slices first (they do not depend on the down GEMV, so these loads overlap it),
      waits until every down tile is done (acquire), loads the low-rank activations, and per stream s = 0..3:
      gate = bf16(low @ W_s^T * scale) (= F.linear output), acc += sigmoid(gate) * xn_s; then acc / HC
      (= hc_gate_mix, same stream order) -> block_input [M, H].

No co-residency requirement: down CTAs have the lowest block ids, so with in-order block dispatch the waiting up
CTAs can never keep a down CTA from being scheduled (and the default grid, 144 + 64 CTAs at 3 CTAs/SM, is fully
resident anyway). The last up CTA to leave the wait resets the done/depart counters. Counters are per-(device,
stream) persistent int32 buffers that are zero between calls (each call's last CTAs reset them), so the path is
CUDA-graph capturable with no host sync. All reductions are in a fixed order (no float atomics): bit-identical
across repeated calls and graph replays. Within M <= 16 the launch config does not depend on M, so a row's result
does not depend on the batch size either.

Math = the stock chain (fp32 accumulation; bf16 roundings at the same points); only the fp32 summation order of
the down GEMV differs from the unfused skinny86 / w8 kernels (different split-K).
"""
import torch
import triton
import triton.language as tl

MAX_M = 16

CL = tl.constexpr(32)  # int32 counters are 32 apart (one 128-byte line each): down tile t at t * CL
DONE = tl.constexpr(32 * 32)  # down tiles finished (low-rank / injection written)
DEPART = tl.constexpr(33 * 32)  # up CTAs past the wait


@triton.jit
def _ld_acquire(ptr):
    return tl.inline_asm_elementwise("ld.global.acquire.gpu.b32 $0, [$1];", "=r,l", [ptr], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def _wait_geq(ptr, target):
    """Spin with acquire loads (no RMW traffic on the polled line)."""
    c = _ld_acquire(ptr)
    while c < target:
        c = _ld_acquire(ptr)


@triton.jit
def _down_role(pid, x_ptr, sxm, wd_ptr, sd_ptr, part_ptr, cnt_ptr, low_ptr, inj_ptr, M,
               K: tl.constexpr, N_W: tl.constexpr, R: tl.constexpr, NI: tl.constexpr, HC: tl.constexpr,
               BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, NP: tl.constexpr, SIGNAL: tl.constexpr):
    pid_n = pid // SPLIT
    pid_k = pid % SPLIT
    rm = tl.arange(0, 16)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    K_PER: tl.constexpr = K // SPLIT
    k_lo = pid_k * K_PER
    m_mask = rm[:, None] < M
    n_mask = rn[:, None] < N_W
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for i in range(K_PER // BK):
        kk = k_lo + i * BK + rk
        x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=m_mask, other=0.0)
        w = tl.load(wd_ptr + rn[:, None] * K + kk[None, :], mask=n_mask, other=0, eviction_policy="evict_first")
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)  # |q| <= 127 is exact in bf16
    tl.store(part_ptr + (pid_k * 16 + rm[:, None]) * NP + rn[None, :], acc, mask=m_mask)
    tl.debug_barrier()  # every thread's partial is stored before this CTA arrives
    arrived = tl.atomic_add(cnt_ptr + pid_n * CL, 1, sem="acq_rel", scope="gpu")
    if arrived == SPLIT - 1:  # last CTA of this tile: fixed-order sum + epilogue, then reset the counter
        tot = tl.zeros((16, BN), dtype=tl.float32)
        for s in tl.static_range(SPLIT):
            tot += tl.load(part_ptr + (s * 16 + rm[:, None]) * NP + rn[None, :], mask=m_mask, other=0.0,
                           cache_modifier=".cg")
        sc = tl.load(sd_ptr + rn, mask=rn < N_W, other=0.0)
        v = (tot * sc[None, :]).to(tl.bfloat16)  # the GEMV output (bf16), as F.linear / skinny86 store it
        vf = v.to(tl.float32) / HC  # hc_silu
        y = vf * tl.sigmoid(vf)
        tl.store(low_ptr + rm[:, None] * R + rn[None, :], y.to(tl.bfloat16), mask=m_mask & (rn[None, :] < R))
        if NI > 0:
            tl.store(inj_ptr + rm[:, None] * NI + (rn[None, :] - R), v,
                     mask=m_mask & (rn[None, :] >= R) & (rn[None, :] < R + NI))
        tl.atomic_xchg(cnt_ptr + pid_n * CL, 0, sem="relaxed", scope="gpu")
        if SIGNAL:
            tl.debug_barrier()  # low-rank / injection stores of all threads precede the release
            tl.atomic_add(cnt_ptr + DONE, 1, sem="release", scope="gpu")


@triton.jit
def _up_role(pid, xn_ptr, sxn, low_ptr, wu_ptr, su_ptr, out_ptr, cnt_ptr, M,
             H: tl.constexpr, R: tl.constexpr, BH: tl.constexpr, WAIT: tl.constexpr, NT: tl.constexpr,
             G2: tl.constexpr):
    rr = tl.arange(0, R)
    rm = tl.arange(0, 16)
    m_mask = rm[:, None] < M
    cb = pid * BH + tl.arange(0, BH)
    # independent of the down GEMV: issued first (overlaps it in the single-launch mode)
    w0 = tl.load(wu_ptr + cb[:, None] * R + rr[None, :], eviction_policy="evict_first")
    w1 = tl.load(wu_ptr + (H + cb)[:, None] * R + rr[None, :], eviction_policy="evict_first")
    w2 = tl.load(wu_ptr + (2 * H + cb)[:, None] * R + rr[None, :], eviction_policy="evict_first")
    w3 = tl.load(wu_ptr + (3 * H + cb)[:, None] * R + rr[None, :], eviction_policy="evict_first")
    s0 = tl.load(su_ptr + cb)
    s1 = tl.load(su_ptr + H + cb)
    s2 = tl.load(su_ptr + 2 * H + cb)
    s3 = tl.load(su_ptr + 3 * H + cb)
    xp = xn_ptr + rm[:, None] * sxn + cb[None, :]
    x0 = tl.load(xp, mask=m_mask, other=0.0)
    x1 = tl.load(xp + H, mask=m_mask, other=0.0)
    x2 = tl.load(xp + 2 * H, mask=m_mask, other=0.0)
    x3 = tl.load(xp + 3 * H, mask=m_mask, other=0.0)
    if WAIT:
        _wait_geq(cnt_ptr + DONE, NT)
        d = tl.atomic_add(cnt_ptr + DEPART, 1, sem="relaxed", scope="gpu")
        if d == G2 - 1:  # every up CTA has passed the wait: reset for the next call
            tl.atomic_xchg(cnt_ptr + DONE, 0, sem="relaxed", scope="gpu")
            tl.atomic_xchg(cnt_ptr + DEPART, 0, sem="relaxed", scope="gpu")
    a = tl.load(low_ptr + rm[:, None] * R + rr[None, :], mask=m_mask, other=0.0, cache_modifier=".cg")
    # hc_gate_mix: acc = 0; acc += sigmoid(g_s) * x_s for s = 0..3; acc /= HC, with g_s the bf16 F.linear output
    mix = tl.zeros((16, BH), dtype=tl.float32)
    g = tl.dot(a, tl.trans(w0.to(tl.bfloat16)))
    mix += tl.sigmoid((g * s0[None, :]).to(tl.bfloat16).to(tl.float32)) * x0.to(tl.float32)
    g = tl.dot(a, tl.trans(w1.to(tl.bfloat16)))
    mix += tl.sigmoid((g * s1[None, :]).to(tl.bfloat16).to(tl.float32)) * x1.to(tl.float32)
    g = tl.dot(a, tl.trans(w2.to(tl.bfloat16)))
    mix += tl.sigmoid((g * s2[None, :]).to(tl.bfloat16).to(tl.float32)) * x2.to(tl.float32)
    g = tl.dot(a, tl.trans(w3.to(tl.bfloat16)))
    mix += tl.sigmoid((g * s3[None, :]).to(tl.bfloat16).to(tl.float32)) * x3.to(tl.float32)
    mix /= 4
    tl.store(out_ptr + rm[:, None] * H + cb[None, :], mix.to(tl.bfloat16), mask=m_mask)


@triton.jit(do_not_specialize=["M"])
def _hc_mix_kernel(x_ptr, sxm, wd_ptr, sd_ptr, part_ptr, cnt_ptr, low_ptr, inj_ptr, wu_ptr, su_ptr, out_ptr, M,
                   K: tl.constexpr, N_W: tl.constexpr, R: tl.constexpr, NI: tl.constexpr, HC: tl.constexpr,
                   H: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, NP: tl.constexpr,
                   BH: tl.constexpr, MODE: tl.constexpr):
    """MODE 0: one launch (down CTAs first, then up CTAs that wait for every down tile). MODE 1 / 2: down / up
    roles as two launches (no in-kernel wait)."""
    NT: tl.constexpr = NP // BN
    G1: tl.constexpr = NT * SPLIT
    G2: tl.constexpr = H // BH
    pid = tl.program_id(0)
    if MODE == 1:
        _down_role(pid, x_ptr, sxm, wd_ptr, sd_ptr, part_ptr, cnt_ptr, low_ptr, inj_ptr, M,
                   K, N_W, R, NI, HC, BN, BK, SPLIT, NP, False)
    elif MODE == 2:
        _up_role(pid, x_ptr, sxm, low_ptr, wu_ptr, su_ptr, out_ptr, cnt_ptr, M, H, R, BH, False, NT, G2)
    else:
        if pid < G1:
            _down_role(pid, x_ptr, sxm, wd_ptr, sd_ptr, part_ptr, cnt_ptr, low_ptr, inj_ptr, M,
                       K, N_W, R, NI, HC, BN, BK, SPLIT, NP, True)
        else:
            _up_role(pid - G1, x_ptr, sxm, low_ptr, wu_ptr, su_ptr, out_ptr, cnt_ptr, M, H, R, BH, True, NT, G2)


# ---- host side --------------------------------------------------------------------------------------------------
# cfg = (BN, BK, SPLIT, BH, num_warps, num_stages, MODE), from the sweeps in notes/hcfuse.md (RTX 3090). One config
# for every M <= 16: 9 x 16 = 144 down CTAs (8 KB of weights each) + 64 up CTAs (32 KB each).
CFG = (32, 128, 16, 32, 4, 4, 0)

_COUNTERS: dict = {}
_NCNT = 34 * 32
LAST: list = []  # compiled kernels of the last call (inspection: n_regs, metadata.shared)


def _counters(device: torch.device) -> torch.Tensor:
    """Per-(device, stream) int32 counters, one 128-byte line each: down-tile arrivals at t * 32 (t < 32), tiles
    done at 32 * 32, up CTAs departed at 33 * 32. Zero between calls (each call's last CTAs reset theirs). Keyed by
    stream so mixes on concurrent streams never share counters. If first needed during CUDA-graph capture, the
    zero-fill is captured too and re-runs on replay (harmless: the buffer is zero at every kernel boundary)."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    cnt = _COUNTERS.get(key)
    if cnt is None:
        cnt = _COUNTERS[key] = torch.zeros(_NCNT, dtype=torch.int32, device=device)
    return cnt


def supported(xn: torch.Tensor, wd: torch.Tensor, wu: torch.Tensor, hc_count: int, rank: int, n_inj: int,
              cfg=None) -> bool:
    if not (xn.dim() == 2 and xn.dtype == torch.bfloat16 and xn.is_cuda and xn.stride(1) == 1):
        return False
    m, k = xn.shape
    bn, bk, split, bh = (cfg or CFG)[:4]
    if not 1 <= m <= MAX_M or hc_count != 4 or rank < 16 or rank & (rank - 1) or n_inj > 16:
        return False
    if wd.dtype != torch.int8 or wu.dtype != torch.int8 or not (wd.is_contiguous() and wu.is_contiguous()):
        return False
    h = k // hc_count
    return (wd.dim() == 2 and wd.shape[1] == k and wd.shape[0] >= rank + n_inj and tuple(wu.shape) == (k, rank)
            and k % (split * bk) == 0 and h % bh == 0 and triton.cdiv(rank + n_inj, bn) <= 32)


def hc_mix(xn: torch.Tensor, wd: torch.Tensor, sd: torch.Tensor, wu: torch.Tensor, su: torch.Tensor,
           hc_count: int, rank: int, n_inj: int, cfg=None, mode: int | None = None):
    """xn [M, HC*H] bf16 (normalized multi-stream state); wd int8 [>= rank + n_inj, HC*H] (+ fp32 scale sd [N]);
    wu int8 [HC*H, rank] (+ fp32 scale su). Returns (block_input [M, H] bf16, injection [M, n_inj] bf16 or None).
    Call supported() first."""
    m, k = xn.shape
    bn, bk, split, bh, nw, ns, md = cfg or CFG
    if mode is not None:
        md = mode
    h = k // hc_count
    nt = triton.cdiv(rank + n_inj, bn)
    np_ = nt * bn
    dev = xn.device
    out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    inj = torch.empty((m, max(n_inj, 1)), dtype=torch.bfloat16, device=dev)
    low = torch.empty((m, rank), dtype=torch.bfloat16, device=dev)
    part = torch.empty((split * 16 * np_,), dtype=torch.float32, device=dev)
    cnt = _counters(dev)
    g1, g2 = nt * split, h // bh
    args = (xn, xn.stride(0), wd, sd, part, cnt, low, inj, wu, su, out, m)
    kw = dict(K=k, N_W=wd.shape[0], R=rank, NI=n_inj, HC=hc_count, H=h, BN=bn, BK=bk, SPLIT=split, NP=np_, BH=bh,
              num_warps=nw, num_stages=ns)
    if md == 0:
        LAST[:] = [_hc_mix_kernel[(g1 + g2,)](*args, MODE=0, **kw)]
    else:
        LAST[:] = [_hc_mix_kernel[(g1,)](*args, MODE=1, **kw), _hc_mix_kernel[(g2,)](*args, MODE=2, **kw)]
    return out, (inj if n_inj > 0 else None)
