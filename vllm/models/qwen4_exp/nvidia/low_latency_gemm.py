# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp decode GEMM selection on Ampere, Ada, Hopper, and Blackwell.

Dispatch follows Kimi-K3 and uses the local `(N, K)` shape and token count.
Plans contain measured CUDA graph capture sizes; other token counts use the
standard linear implementation.
"""

import functools

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


# SM80 (CMP 170HX / A100) CuTe-DSL CuteSkinnyGemm plans selected by CUDA-graph
# (hot + L2-flushed) autotuning across Qwen4-35B-A3B and DFlash2 BF16 shapes.
_SM80_GEMM_PLANS_KP: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection (1.26x-1.41x over cuBLAS for M=1..4).
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 4, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 4, k_unroll=4, vector_width=4, static_k=2048),
    },
    # QSA fused QKV/gate + indexer Q/K projection (1.36x-1.56x for M=1..4).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # PLE fused KV projection (1.36x-1.54x for M=1..4).
    (10240, 2048): {
        1: SkinnyGemmConfig(1, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN and QSA output projections (1.37x-1.47x for M=1..4).
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=2, vector_width=4, static_k=4096),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=4096),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=2, vector_width=8, static_k=4096),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=8, static_k=4096),
    },
    # Shared-expert fused gate/up projection (1.44x-1.68x for M=1..4).
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=2, vector_width=8, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # Shared-expert down projection (1.20x-1.70x up to M=16).
    (2048, 512): {
        1: SkinnyGemmConfig(1, 32, 2, k_unroll=2, vector_width=8, static_k=512),
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=4, vector_width=4, static_k=512),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=4, vector_width=4, static_k=512),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=1, vector_width=8, static_k=512),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=1, vector_width=4, static_k=512),
        8: SkinnyGemmConfig(8, 32, 4, k_unroll=1, vector_width=4, static_k=512),
        9: SkinnyGemmConfig(9, 32, 2, k_unroll=1, vector_width=8, static_k=512),
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=1, vector_width=8, static_k=512),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=1, vector_width=8, static_k=512),
    },
    # MoE router gate (1.05x-2.09x up to M=16).
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=8, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
        9: SkinnyGemmConfig(9, 128, 1, k_unroll=4, vector_width=8, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=4, vector_width=8, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=4, vector_width=8, static_k=2048),
    },
    # GDN fused B/A projection (1.41x-2.89x up to M=16).
    (64, 2048): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=8, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=1, vector_width=8, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=2, vector_width=8, static_k=2048),
        9: SkinnyGemmConfig(9, 256, 2, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 256, 2, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # Shared-expert scalar gate (1.23x-2.58x up to M=16).
    (1, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=8, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
        9: SkinnyGemmConfig(9, 128, 1, k_unroll=1, vector_width=8, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=1, vector_width=8, static_k=2048),
        16: SkinnyGemmConfig(16, 256, 1, k_unroll=1, vector_width=4, static_k=2048),
    },
    # Final HC down projection (1.20x-1.96x for M=1..6).
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=4, vector_width=4, static_k=8192),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=8, static_k=8192),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=2, vector_width=8, static_k=8192),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=8192),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=4, vector_width=4, static_k=8192),
    },
    # LM head (1.04x for M=1..4; M=5..64 uses SM80 Triton TC below).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=8, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 4, k_unroll=1, vector_width=8, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 4, k_unroll=2, vector_width=4, static_k=2048),
    },
    # DFlash2 context feature combine FC (1.26x-1.44x for M=1..4).
    (2048, 10240): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=10240),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=10240),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=2, vector_width=4, static_k=10240),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=8, static_k=10240),
    },
    # DFlash2 QKV projection (1.26x-1.37x for M=1..4).
    (2560, 2048): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
}


# SM80 Triton Tensor-Core GEMM plans for M=5..128 where cuBLAS uses 64x64 / split-K
# heuristics (~55-65% HBM utilization) while Triton mma.sync reaches ~80-90% HBM.
# Tuple format: (min_m, max_m, split_k, transposed, block_m, block_n, block_k, num_warps, num_stages)
_Sm80TcEntry = tuple[int, int, int, bool, int, int, int, int, int]
_SM80_TC_GEMM_PLANS: dict[tuple[int, int], tuple[_Sm80TcEntry, ...]] = {
    (12288, 2048): (
        (5, 16, 1, False, 16, 32, 64, 2, 3),
        (17, 32, 1, False, 32, 64, 64, 2, 3),
        (33, 64, 1, True, 64, 64, 64, 4, 3),
        (65, 128, 1, False, 64, 128, 64, 8, 3),
    ),
    (9856, 2048): (
        (5, 16, 1, False, 16, 64, 128, 4, 3),
        (17, 32, 1, False, 32, 64, 64, 2, 4),
        (33, 64, 1, False, 64, 64, 64, 4, 3),
        (65, 128, 1, True, 64, 128, 64, 4, 3),
    ),
    (10240, 2048): (
        (5, 16, 1, False, 16, 32, 64, 2, 4),
        (17, 32, 1, False, 32, 64, 64, 2, 4),
        (33, 64, 1, True, 64, 64, 64, 4, 3),
        (65, 128, 1, True, 64, 128, 64, 4, 3),
    ),
    (2048, 4096): (
        (5, 16, 1, True, 16, 32, 128, 4, 4),
        (17, 32, 1, False, 32, 32, 128, 4, 4),
        (33, 48, 4, True, 64, 64, 128, 4, 3),
    ),
    (1024, 2048): (
        (5, 16, 4, True, 16, 64, 128, 2, 4),
        (17, 32, 4, True, 32, 64, 128, 4, 4),
        (33, 48, 4, True, 64, 64, 128, 4, 4),
        (49, 64, 4, False, 64, 64, 64, 4, 4),
    ),
    # Shared-expert down projection (M=1..16 hits CuteSkinnyGemm, M=17..128 hits TC).
    (2048, 512): (
        (17, 24, 1, False, 32, 32, 64, 2, 4),
        (25, 32, 1, True, 32, 32, 64, 2, 4),
        (33, 48, 1, False, 64, 32, 64, 2, 4),
        (49, 64, 1, True, 64, 32, 64, 2, 4),
        (65, 128, 1, False, 64, 64, 64, 4, 4),
    ),
    # MoE router gate (M=1..16 hits CuteSkinnyGemm, M=17..128 hits TC).
    (256, 2048): (
        (17, 24, 8, False, 32, 32, 128, 8, 4),
        (25, 32, 4, True, 32, 32, 128, 2, 4),
        (33, 48, 8, False, 64, 32, 128, 4, 4),
        (49, 64, 8, False, 64, 32, 64, 4, 4),
        (65, 96, 4, False, 64, 32, 128, 4, 3),
        (97, 128, 4, True, 64, 32, 128, 4, 4),
    ),
    # GDN fused B/A projection (M=1..16 hits CuteSkinnyGemm, M=17..128 hits TC).
    (64, 2048): (
        (17, 24, 4, False, 32, 32, 128, 2, 4),
        (25, 32, 8, False, 32, 32, 128, 4, 4),
        (33, 48, 8, True, 64, 32, 128, 4, 4),
        (49, 64, 8, False, 64, 32, 128, 4, 4),
        (65, 96, 8, True, 64, 32, 128, 8, 3),
        (97, 128, 8, False, 64, 32, 128, 4, 4),
    ),
    (248320, 2048): (
        (5, 16, 1, False, 16, 128, 128, 4, 4),
        (17, 32, 1, False, 32, 128, 128, 8, 4),
        (33, 64, 1, False, 64, 128, 128, 4, 3),
    ),
    # DFlash2 projections: fc, down, qkv, o_proj, grouped_conv kernel_projection.
    (2048, 10240): (
        (5, 16, 4, True, 16, 64, 128, 2, 3),
        (17, 32, 2, True, 32, 64, 128, 4, 4),
        (33, 48, 2, True, 64, 64, 128, 4, 4),
        (49, 64, 2, False, 64, 64, 128, 4, 4),
    ),
    (2048, 6144): (
        (5, 16, 4, True, 16, 64, 128, 4, 4),
        (17, 32, 4, True, 32, 64, 128, 4, 3),
        (33, 48, 2, True, 64, 64, 128, 4, 4),
    ),
    (2560, 2048): (
        (5, 16, 1, False, 16, 64, 128, 4, 4),
        (17, 32, 1, True, 32, 64, 128, 4, 4),
    ),
    (2048, 2048): (
        (5, 8, 4, False, 16, 32, 64, 2, 4),
        (9, 16, 1, True, 16, 32, 128, 2, 4),
        (17, 32, 1, True, 32, 32, 128, 4, 4),
        (96, 128, 4, False, 64, 64, 64, 2, 3),
    ),
    (512, 2048): (
        (5, 8, 4, False, 16, 32, 128, 4, 4),
        (9, 16, 4, True, 16, 32, 128, 4, 3),
        (17, 32, 4, False, 32, 32, 128, 2, 4),
        (33, 64, 4, False, 64, 32, 128, 4, 4),
        (65, 128, 4, False, 64, 64, 64, 4, 4),
    ),
}


@triton.jit
def _sm80_tc_gemm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    TRANSPOSED: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    num_k = tl.cdiv(K, BLOCK_K)
    k_per_split = tl.cdiv(num_k, SPLIT_K)
    k_begin = pid_k * k_per_split
    k_end = tl.minimum(k_begin + k_per_split, num_k)

    if TRANSPOSED:
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k_idx in range(k_begin, k_end):
            k_offs = k_idx * BLOCK_K + offs_k
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk,
                mask=mask_n[:, None] & (k_offs[None, :] < K),
                other=0.0,
                eviction_policy="evict_first",
            )
            x = tl.load(
                x_ptr + offs_m[None, :] * stride_xm + k_offs[:, None] * stride_xk,
                mask=mask_m[None, :] & (k_offs[:, None] < K),
                other=0.0,
            )
            acc = tl.dot(w, x, acc)
        if SPLIT_K == 1:
            tl.store(
                y_ptr + offs_m[None, :].to(tl.int64) * stride_ym + offs_n[:, None] * stride_yn,
                acc.to(y_ptr.dtype.element_ty),
                mask=mask_n[:, None] & mask_m[None, :],
            )
        else:
            tl.store(
                y_ptr
                + pid_k.to(tl.int64) * (M * N)
                + offs_m[None, :].to(tl.int64) * stride_ym
                + offs_n[:, None] * stride_yn,
                acc,
                mask=mask_n[:, None] & mask_m[None, :],
            )
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_idx in range(k_begin, k_end):
            k_offs = k_idx * BLOCK_K + offs_k
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=mask_m[:, None] & (k_offs[None, :] < K),
                other=0.0,
            )
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk,
                mask=mask_n[:, None] & (k_offs[None, :] < K),
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = tl.dot(x, tl.trans(w), acc)
        if SPLIT_K == 1:
            tl.store(
                y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :] * stride_yn,
                acc.to(y_ptr.dtype.element_ty),
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            tl.store(
                y_ptr
                + pid_k.to(tl.int64) * (M * N)
                + offs_m[:, None].to(tl.int64) * stride_ym
                + offs_n[None, :] * stride_yn,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )


@triton.jit
def _sm80_tc_splitk_reduce_kernel(
    partials_ptr,
    out_ptr,
    numel,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(partials_ptr + k * numel + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sm80_splitk_reduce_silu_mul_kernel(
    part_ptr,
    out_ptr,
    M,
    HALF_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Fused split-K reduce + silu(gate) * up for shared-expert gate_up_proj."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < HALF_N
    N = 2 * HALF_N
    stride_k = M * N
    base_g = row * N + offs
    base_u = row * N + HALF_N + offs
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc_g += tl.load(part_ptr + k * stride_k + base_g, mask=mask, other=0.0)
        acc_u += tl.load(part_ptr + k * stride_k + base_u, mask=mask, other=0.0)
    # Match unfused BF16 boundary before silu_and_mul.
    g_f = acc_g.to(out_ptr.dtype.element_ty).to(tl.float32)
    u_f = acc_u.to(out_ptr.dtype.element_ty).to(tl.float32)
    val = (g_f * tl.sigmoid(g_f)) * u_f
    tl.store(out_ptr + row * HALF_N + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


def _run_sm80_tc_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    entry: _Sm80TcEntry,
) -> torch.Tensor:
    _, _, sk, tr, bm, bn, bk, nw, ns = entry
    M, K = x.shape
    N = w.shape[0]
    if sk == 1:
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(N, bn), triton.cdiv(M, bm), 1)
        _sm80_tc_gemm_kernel[grid](
            x,
            w,
            y,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            y.stride(0),
            y.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            SPLIT_K=1,
            TRANSPOSED=tr,
            num_warps=nw,
            num_stages=ns,
        )
        return y
    partials = torch.empty((sk, M, N), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(N, bn), triton.cdiv(M, bm), sk)
    _sm80_tc_gemm_kernel[grid](
        x,
        w,
        partials,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        N,
        1,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        SPLIT_K=sk,
        TRANSPOSED=tr,
        num_warps=nw,
        num_stages=ns,
    )
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    numel = M * N
    _sm80_tc_splitk_reduce_kernel[(triton.cdiv(numel, 512),)](
        partials,
        y,
        numel,
        SPLIT_K=sk,
        BLOCK=512,
        num_warps=4,
    )
    return y

QWEN4_EXP_SM103_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=4),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=4),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4 (GB300).
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=4, vector_width=4),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2),
        2: SkinnyGemmConfig(2, 32, 4, k_unroll=2),
    },
    # GDN and QSA output projections, TP=1 (DGX Station GB300).
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=6144),
        2: SkinnyGemmConfig(2, 128, 2, static_k=6144),
    },
    # GDN fused B/A projection, TP=1.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=1.
    (13952, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=6, vector_width=2, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=1.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # Shared-expert down projection, TP=1.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 160, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, vector_width=4),
    },
    # HC final down projection, TP=1.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=2, static_k=10240),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=2, static_k=10240),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
    },
}

# H200 plans selected by exhaustive CUDA graph replay measurements over
# M={1, 2, 4, 8, 16}. Only points that beat the standard linear implementation
# in both hot-cache and L2-flush measurements are retained; other token counts
# keep the standard implementation and its GEMM heuristics.
QWEN4_EXP_SM90_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=6, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=3, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=1, vector_width=8),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=2, static_k=1536),
        2: SkinnyGemmConfig(2, 128, 4, vector_width=4, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=6, vector_width=4),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 3, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=5, vector_width=4),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=2, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, static_k=10240),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=10),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=10),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=10),
    },
    # Qwen4-35B-A3B TP=1. Shared-expert GEMMs overlap the routed experts on the
    # aux stream, so they only win at small M (down_proj never does).
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 256, 1),
        3: SkinnyGemmConfig(3, 256, 1),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 256, 1),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=6, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=6, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 8, k_unroll=6, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 8, k_unroll=2, vector_width=4, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk.
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 256, 2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=6, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 8, vector_width=4),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 4),
        2: SkinnyGemmConfig(2, 256, 4),
        3: SkinnyGemmConfig(3, 128, 2),
        4: SkinnyGemmConfig(4, 128, 2),
        8: SkinnyGemmConfig(8, 128, 4, vector_width=4, static_k=4096),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 256, 1),
        3: SkinnyGemmConfig(3, 256, 2, k_unroll=6),
        4: SkinnyGemmConfig(4, 256, 2),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4),
        12: SkinnyGemmConfig(12, 128, 2, k_unroll=2),
    },
    # shared_expert.gate_up_proj.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 256, 4, k_unroll=4),
        2: SkinnyGemmConfig(2, 256, 2, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 256, 2, vector_width=4),
    },
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=3, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=6, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=6, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # ple.kv_proj.
    (10240, 2048): {
        1: SkinnyGemmConfig(1, 256, 2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=3, vector_width=2, static_k=2048),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=4),
        4: SkinnyGemmConfig(4, 256, 2, k_unroll=4),
        8: SkinnyGemmConfig(8, 256, 2, k_unroll=4),
        12: SkinnyGemmConfig(12, 256, 2, k_unroll=4),
        16: SkinnyGemmConfig(16, 256, 2, k_unroll=6, static_k=8192),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 256, 4),
        2: SkinnyGemmConfig(2, 128, 4),
        3: SkinnyGemmConfig(3, 128, 4),
        4: SkinnyGemmConfig(4, 128, 2),
        8: SkinnyGemmConfig(8, 64, 4, k_unroll=3, vector_width=4, static_k=2048),
    },
    # lm_head.
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=2),
        3: SkinnyGemmConfig(3, 32, 4, k_unroll=2),
        4: SkinnyGemmConfig(4, 32, 4, k_unroll=2, vector_width=4),
    },
}


# B200 plans for TP=4 and TP=1; the winning configs differ from the B300 table.
QWEN4_EXP_SM100_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, static_k=10240),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, static_k=10240),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 256, 1),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=1536),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=1536),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
    },
    # Router, replicated at every TP size.
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection, TP=8.
    (12, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=8.
    (160, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=8.
    (2048, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 2, static_k=2560),
    },
    # GDN and QSA output projections, TP=8.
    (2560, 768): {
        1: SkinnyGemmConfig(1, 32, 4, vector_width=4, static_k=768),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=4, static_k=768),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=4, vector_width=4, static_k=768),
    },
    # QSA fused QKV/gate + replicated KV and indexer Q/K, TP=8.
    (2688, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 2, static_k=2560),
    },
    # LM head, TP=8.
    (31040, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=4, vector_width=4),
    },
    # GDN fused B/A projection, TP=1.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=2, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=1.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, static_k=2560),
    },
    # Shared-expert down projection, TP=1.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 160, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, vector_width=4),
    },
    # GDN and QSA output projections, TP=1.
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=2, static_k=6144),
        2: SkinnyGemmConfig(2, 128, 2, static_k=6144),
    },
    # GDN fused B/A projection, TP=2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=2.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # GDN and QSA output projections, TP=2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, static_k=3072),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2),
    },
    # QSA fused QKV/gate + KV and replicated indexer Q/K, TP=2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=4, static_k=2560),
    },
    # LM head, TP=2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=2),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
    },
}


# DGX Spark (GB10) plans for TP=1 and TP=2 local shapes.
QWEN4_EXP_SM121_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # Shared-expert gate.
    (1, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection, TP=2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1),
    },
    # Router.
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 2, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 2, k_unroll=2, static_k=2560),
    },
    # Shared-expert fused gate/up, TP=2; retain after indexer fusion.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1, static_k=2560),
    },
    # Shared-expert fused gate/up projection.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, static_k=2560),
    },
    # Shared-expert down projection.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=2, static_k=640),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=640),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=2, static_k=640),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=4, vector_width=4, static_k=640),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=640),
    },
    # GDN and QSA output projections, TP=2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=3072),
    },
    # GDN and QSA output projections.
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=6144),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=6144),
        16: SkinnyGemmConfig(16, 32, 1, static_k=6144),
    },
    # QSA fused QKV/gate projection, TP=2 (LoRA keeps the indexer projection separate).
    (6656, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection, TP=2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 4, vector_width=2, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # HC up projection.
    (10240, 320): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=320),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=320),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection.
    (13952, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection.
    (16384, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
    },
    # LM head, TP=2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2),
    },
    # --- Qwen4-35B-A3B (hidden_size=2048) TP=1 and TP=2 shapes ---
    # shared_expert.down_proj (TP=2).
    (2048, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=256),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=256),
        3: SkinnyGemmConfig(3, 64, 1, vector_width=2, static_k=256),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=2),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4),
    },
    # hyperconnection.up.
    (8192, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=256),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=256),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=2, static_k=256),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=2, static_k=256),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=256),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
    },
    # shared_expert.down_proj (TP=1).
    (2048, 512): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=512),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=512),
        3: SkinnyGemmConfig(3, 32, 2, vector_width=2, static_k=512),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=512),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=512),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=512),
        12: SkinnyGemmConfig(12, 32, 1, vector_width=2, static_k=512),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2),
    },
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_ba (TP=2).
    (32, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2),
        12: SkinnyGemmConfig(12, 128, 1),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # linear_attn.in_proj_ba (TP=1).
    (64, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=2, vector_width=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, vector_width=4, static_k=2048),
    },
    # shared_expert.gate_up_proj (TP=2).
    (512, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # shared_expert.gate_up (TP=1) / mtp.fc (TP=2).
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # GDN+QSA out_proj + PLE kv_proj (TP=2) / mtp.fc (TP=1).
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # ple.kv_proj (TP=1).
    (4096, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # self_attn.qkv_proj unmerged (TP=2).
    (4608, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk (TP=2).
    (5248, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # linear_attn.in_proj_qkvz (TP=2).
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # self_attn.qkv_proj unmerged (TP=1).
    (9216, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk (TP=1).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # linear_attn.in_proj_qkvz (TP=1).
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 32, 4, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # lm_head (TP=2).
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # lm_head (TP=1).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, static_k=2048),
    },
    # GDN+QSA out_proj (TP=1).
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=4096),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=2, static_k=4096),
        3: SkinnyGemmConfig(3, 32, 1, static_k=4096),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=2, static_k=4096),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=4096),
        8: SkinnyGemmConfig(8, 64, 1, static_k=4096),
        12: SkinnyGemmConfig(12, 128, 1, vector_width=4, static_k=4096),
        16: SkinnyGemmConfig(16, 64, 2, static_k=4096),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 128, 2, static_k=8192),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=8192),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=8192),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=8192),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=8192),
        8: SkinnyGemmConfig(8, 128, 2, static_k=8192),
        12: SkinnyGemmConfig(12, 128, 2, static_k=8192),
        16: SkinnyGemmConfig(16, 128, 2, vector_width=4, static_k=8192),
    },
    # LM head.
    (248320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
}


QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # --- TP=1 shapes on SM120 (RTX PRO 6000 Blackwell) ---
    # GDN fused B/A projection (avoids SM80 cutlass_80_wmma grid=[4,1,1] fallback).
    (64, 2048): {
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 4, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
    },
    # MoE router gate (avoids SM80 cutlass_80_wmma grid=[8,2,1] critical-path stall).
    (256, 2048): {
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # Shared-expert fused gate/up projection.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # GDN and QSA output projections.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=4096),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=4096),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
    },
    # QSA fused QKV/gate + indexer Q/K projection (8192 + 512 + 512 + 640 = 9856).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN fused QKVZ projection.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # LM head (TP1: 248320 x 2048).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # --- TP=2 sharded shapes on SM120 ---
    # GDN fused B/A projection (TP2: 64 / 2 = 32).
    (32, 2048): {
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=4, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # Shared-expert fused gate/up projection (TP2: 1024 / 2 = 512).
    (512, 2048): {
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN/QSA output projections (TP2: K = 4096 / 2 = 2048) and MTP fc layers.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=4, vector_width=4, static_k=2048),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection (TP2: 9216/2 + 640 = 5248).
    (5248, 2048): {
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN fused QKVZ projection (TP2: 12288 / 2 = 6144).
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # LM head (TP2: 248320 / 2 = 124160).
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
}


# A800 (SM80) plans for Qwen4-35B-A3B TP=1, selected by CUDA graph replay
# measurements over M={1, 2, 3, 4, 6, 8, 12, 16}. Only points that beat
# F.linear in both hot-cache and L2-flush measurements without aux-stream
# contention against routed MoE experts are retained.
_SM80_GEMM_PLANS_UPSTREAM: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # shared_expert.gate_up_proj.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, static_k=2048),
    },
    # shared_expert.down_proj (small M only to avoid aux-stream MoE contention).
    (2048, 512): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=512),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=4096),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=4096),
    },
    # self_attn.qkv_proj + index_qk.
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, static_k=8192),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, static_k=8192),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, static_k=8192),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, static_k=8192),
    },
    # lm_head.
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2048),
    },
}
# Plans tuned on the CMP 170HX (kp/snailbrainx) win per shape; upstream fills the rest.
QWEN4_EXP_SM80_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    **_SM80_GEMM_PLANS_UPSTREAM,
    **_SM80_GEMM_PLANS_KP,
}


# Ada (RTX 4090 / SM89) plans for Qwen4-35B-A3B TP=1. Shared-expert GEMMs
# overlap routed MoE on the aux stream and are omitted based on E2E ablation.
QWEN4_EXP_SM89_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=6),
        4: SkinnyGemmConfig(4, 32, 1),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1),
        12: SkinnyGemmConfig(12, 32, 1),
        16: SkinnyGemmConfig(16, 32, 2, vector_width=4, static_k=2048),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=3, vector_width=4),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=3, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1),
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=3),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 128, 4),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
    },
    # hyper_connection.input_mix_weight_up.
    (8192, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=256),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=256),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=256),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=256),
        6: SkinnyGemmConfig(6, 32, 1),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=256),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 128, 1, static_k=8192),
        3: SkinnyGemmConfig(3, 256, 1),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
        6: SkinnyGemmConfig(6, 128, 1, static_k=8192),
        8: SkinnyGemmConfig(8, 256, 4, static_k=8192),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=3, vector_width=4),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=3),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=3),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 2),
    },
}


QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (8, 9): QWEN4_EXP_SM89_GEMM_PLANS,
    (8, 0): QWEN4_EXP_SM80_GEMM_PLANS,
    (12, 0): QWEN4_EXP_SM120_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
}


def _is_packed_row_major(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.stride() == (tensor.shape[1], 1)


def _runtime_ok(
    x: torch.Tensor, weight: torch.Tensor, config: SkinnyGemmConfig
) -> bool:
    return (
        not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and row_stride_ok(x, config)
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    )


class _Qwen4ExpLowLatencyApply:
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None and not envs.VLLM_BATCH_INVARIANT:
            return torch.ops.vllm.qwen4_exp_low_latency_gemm(x, layer.weight)
        return super().apply(layer, x, bias)  # type: ignore[misc]


class Qwen4ExpLowLatencyLinearMethod(_Qwen4ExpLowLatencyApply, UnquantizedLinearMethod):
    pass


class Qwen4ExpLowLatencyEmbeddingMethod(
    _Qwen4ExpLowLatencyApply, UnquantizedEmbeddingMethod
):
    pass


@functools.cache
def _zero_bias(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.zeros(n, dtype=dtype, device=device)


def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    cap = current_platform.get_device_capability()
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(cap, {})
    shape = (weight.shape[0], weight.shape[1])
    plan = plans.get(shape)
    m = x.shape[0]
    config = None if plan is None else plan.get(m)
    if (
        config is not None
        and _runtime_ok(x, weight, config)
        and shape_dynamic_skinny_gemm.is_available()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    # SM120 BF16 TP1 lm_head: at M=17..31 cuBLAS picks an nvjet kernel that takes
    # ~2 ms vs ~0.7 ms (still in cuBLAS 13.10). A 1-D bias routes F.linear through
    # cuBLASLt, which is faster up to M=127 and 3-7% slower from M=128 (cuBLAS 13.4).
    if (
        not envs.VLLM_BATCH_INVARIANT
        and current_platform.get_device_capability() == (12, 0)
        and x.dim() == 2
        and 17 <= x.shape[0] < 128
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and weight.shape == (248320, 2048)
    ):
        bias = _zero_bias(weight.shape[0], weight.dtype, weight.device)
        return torch.nn.functional.linear(x, weight, bias)
    # sm80 (snailbrainx): Triton tensor-core GEMM for M >= 5 on shapes with no
    # upstream skinny plan for this M.
    if (
        cap == (8, 0)
        and m >= 5
        and not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and x.stride(1) == 1
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    ):
        tc_entries = _SM80_TC_GEMM_PLANS.get(shape)
        if tc_entries is not None:
            for entry in tc_entries:
                if entry[0] <= m <= entry[1]:
                    return _run_sm80_tc_gemm(x, weight, entry)
    return torch.nn.functional.linear(x, weight)


def _qwen4_exp_low_latency_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_exp_low_latency_gemm",
    op_func=_qwen4_exp_low_latency_gemm,
    fake_impl=_qwen4_exp_low_latency_gemm_fake,
)


def _qwen4_exp_sm80_shared_gateup_silu(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """SM80 fused shared-expert gate_up_proj (1024x2048) + silu_and_mul for M=3..128.

    Falls back to low_latency_gemm + silu_and_mul for M=1..2 (CuteSkinnyGemm)
    or M>128 (cuBLAS prefill).
    """
    m = x.shape[0]
    n = weight.shape[0]
    half_n = n // 2
    if (
        3 <= m <= 128
        and n == 1024
        and weight.shape[1] == 2048
        and not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and x.stride(1) == 1
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and current_platform.get_device_capability() == (8, 0)
    ):
        if m <= 4:
            sk, bm, nw = 4, 16, 2
        elif m <= 8:
            sk, bm, nw = 4, 16, 4
        elif m <= 16:
            sk, bm, nw = 4, 16, 2
        elif m <= 32:
            sk, bm, nw = 4, 32, 4
        elif m <= 64:
            sk, bm, nw = 4, 64, 4
        else:
            sk, bm, nw = 2, 64, 4
        bn, bk, ns = 64, 128, 4
        parts = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), sk)
        _sm80_tc_gemm_kernel[grid](
            x,
            weight,
            parts,
            m,
            n,
            2048,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            n,
            1,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            SPLIT_K=sk,
            TRANSPOSED=True,
            num_warps=nw,
            num_stages=ns,
        )
        out = torch.empty((m, half_n), dtype=x.dtype, device=x.device)
        _sm80_splitk_reduce_silu_mul_kernel[(m,)](
            parts,
            out,
            m,
            HALF_N=half_n,
            SPLIT_K=sk,
            BLOCK_N=triton.next_power_of_2(half_n),
            num_warps=4,
        )
        return out
    gu = _qwen4_exp_low_latency_gemm(x, weight)
    out = torch.empty((m, half_n), dtype=x.dtype, device=x.device)
    torch.ops._C.silu_and_mul(out, gu)
    return out


def _qwen4_exp_sm80_shared_gateup_silu_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


direct_register_custom_op(
    op_name="qwen4_exp_sm80_shared_gateup_silu",
    op_func=_qwen4_exp_sm80_shared_gateup_silu,
    fake_impl=_qwen4_exp_sm80_shared_gateup_silu_fake,
)


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    cap = current_platform.get_device_capability()
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(cap, {})
    tc_plans = _SM80_TC_GEMM_PLANS if cap == (8, 0) else {}
    if dtype != torch.bfloat16 or (not plans and not tc_plans):
        return
    skinny_ok = shape_dynamic_skinny_gemm.is_available()
    if not skinny_ok and not tc_plans:
        return

    warmup_configs: set[SkinnyGemmConfig] = set()
    for child in module.modules():
        is_linear = (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        )
        # ModelOpt gives an excluded head UnquantizedLinearMethod.
        is_head = isinstance(child, ParallelLMHead) and type(child.quant_method) in (
            UnquantizedEmbeddingMethod,
            UnquantizedLinearMethod,
        )
        if not (is_linear or is_head):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        shape = (weight.shape[0], weight.shape[1])
        plan = plans.get(shape) if skinny_ok else None
        tc_plan = tc_plans.get(shape)
        if plan is None and tc_plan is None:
            continue
        if is_linear:
            child.quant_method = Qwen4ExpLowLatencyLinearMethod()
        else:
            child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()
        if plan is not None:
            warmup_configs.update(plan.values())

    if warmup_configs:
        shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)
