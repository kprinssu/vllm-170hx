# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.linear import LinearBase


@triton.jit
def _rn_sat_s8(x):
    # The exact rounding of the CUDA dynamic_scaled_int8_quant kernel:
    # round-to-nearest-even, saturating to [-128, 127].
    return tl.inline_asm_elementwise(
        "cvt.rni.sat.s8.f32 $0, $1;",
        constraints="=r,f",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.int8)


@triton.jit(do_not_specialize=["M"])
def _silu_and_mul_int8_quant_kernel(
    x_ptr,  # [*bf16] (M, 2 * D), contiguous
    q_ptr,  # *i8 (M, D), contiguous
    s_ptr,  # *f32 (M, 1), contiguous
    M,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    row_in = x_ptr + row.to(tl.int64) * (2 * D)
    gate = tl.load(row_in + offs, mask, other=0.0).to(tl.float32)
    up = tl.load(row_in + D + offs, mask, other=0.0).to(tl.float32)

    # Bit-identical to act_and_mul_kernel (silu_and_mul): SiLU in fp32,
    # rounded to the storage dtype, then multiplied with up (whose +0.0
    # matches the kernel's beta add) and rounded again.
    silu = tl.div_rn(gate, 1.0 + tldevice.exp(-gate))
    act = (silu.to(x_ptr.dtype.element_ty).to(tl.float32) * (up + 0.0)).to(
        x_ptr.dtype.element_ty
    )

    # Bit-identical to dynamic_scaled_int8_quant_kernel: per-row absmax,
    # scale = absmax / 127, and quantization by the separate 127 / absmax
    # factor (zero row -> zero scale and zero output).
    val = act.to(tl.float32)
    absmax = tl.max(tl.abs(val), 0)
    scale = tl.div_rn(absmax, 127.0)
    inv_scale = tl.where(absmax == 0.0, 0.0, tl.div_rn(127.0, absmax))
    tl.store(q_ptr + row.to(tl.int64) * D + offs, _rn_sat_s8(val * inv_scale), mask)
    tl.store(s_ptr + row, scale)


def _silu_and_mul_int8_quant_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, two_d = x.shape
    q = torch.empty((m, two_d // 2), dtype=torch.int8, device=x.device)
    s = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    return q, s


def _silu_and_mul_int8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, two_d = x.shape
    q, s = _silu_and_mul_int8_quant_fake(x)
    if m == 0:
        return q, s
    d = two_d // 2
    _silu_and_mul_int8_quant_kernel[(m,)](
        x,
        q,
        s,
        M=m,
        D=d,
        BLOCK=triton.next_power_of_2(d),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, s


# Keep the M-dependent launch geometry outside Dynamo: vLLM drops shape guards.
direct_register_custom_op(
    op_name="silu_and_mul_int8_quant",
    op_func=_silu_and_mul_int8_quant,
    fake_impl=_silu_and_mul_int8_quant_fake,
)


def silu_and_mul_int8_quant(x: torch.Tensor, linear: LinearBase) -> QuantizedActivation:
    """SiluAndMul + int8 dynamic per-token symmetric quantization."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt8DynamicTokenSym,
    )

    q, s = torch.ops.vllm.silu_and_mul_int8_quant(x)
    return QuantizedActivation(
        data=q,
        scale=s,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kInt8DynamicTokenSym,
    )
