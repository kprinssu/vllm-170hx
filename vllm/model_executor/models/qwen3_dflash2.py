# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from .qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .utils import maybe_prefix


@triton.jit
def _dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) // triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    col_block = tl.program_id(0) % triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    channels = col_block * ELEMENT_BLOCK + tl.arange(0, ELEMENT_BLOCK)
    mask = channels < NUM_CHANNELS
    groups = channels // GROUP_SIZE
    position = row % BLOCK_SIZE

    delta_row = delta_ptr + row * delta_stride_row
    x_row = x_ptr + row * x_stride_row
    accumulator = (
        tl.load(base_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_row + channels, mask=mask, other=0.0).to(tl.float32)

    for tap in tl.static_range(1, TAPS):
        tap_mask = mask & (position >= tap)
        coefficient = tl.load(
            base_ptr + tap * base_stride_tap + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32) + tl.load(
            delta_row + tap * delta_stride_tap + groups,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + (row - tap) * x_stride_row + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += coefficient * x

    tl.store(
        output_ptr + row * output_stride_row + channels,
        accumulator,
        mask=mask,
    )


def dflash2_grouped_conv_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """DFlash2 grouped convolution adapted from LightSeek TokenSpeed PR #1399."""
    num_rows, num_channels = x.shape
    output = torch.empty_like(x)
    if num_rows == 0:
        return output

    element_block = 1024 if num_rows >= 128 and num_channels % 1024 == 0 else 512
    grid = (num_rows * triton.cdiv(num_channels, element_block),)
    _dflash2_grouped_conv_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=base.shape[0],
        ELEMENT_BLOCK=element_block,
        num_warps=4,
    )
    return output


def dflash2_grouped_conv_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="dflash2_grouped_conv",
    op_func=dflash2_grouped_conv_impl,
    fake_impl=dflash2_grouped_conv_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.ops.vllm.dflash2_grouped_conv(x, delta, base, block_size, group_size)


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    if hidden_states.is_cuda:
        return dflash2_grouped_conv(hidden_states, delta, base, block_size, group_size)

    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return output.flatten(-2)


class DFlashGroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        from vllm.v1.worker.gpu.spec_decode.dflash.config import (
            DFlashSpeculatorConfig,
        )

        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        speculator_config = speculative_config.speculator_config
        assert isinstance(speculator_config, DFlashSpeculatorConfig)
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            block_size=speculator_config.num_query_tokens,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=quant_config,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


@triton.jit
def _dflash2_score_edges_kernel(
    predecessor_ptr,
    successor_ptr,
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    output_ptr,
    anchor_stride,
    vocab_size,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    position = tl.program_id(0)
    req_idx = position // NUM_STEPS
    step = position % NUM_STEPS
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    k_mask = k < TOP_K
    r_mask = r < RANK
    candidate_ids = tl.load(
        candidate_ptr + position * TOP_K + k, mask=k_mask, other=0
    ).to(tl.int64)
    if step == 0:
        # The predecessor for the first step is the anchor token.
        anchor = tl.load(anchor_ptr + req_idx * anchor_stride).to(tl.int64)
        anchor = tl.minimum(tl.maximum(0, anchor), vocab_size - 1)
        predecessor_ids = tl.zeros_like(candidate_ids) + anchor
    else:
        predecessor_ids = tl.load(
            candidate_ptr + (position - 1) * TOP_K + k, mask=k_mask, other=0
        ).to(tl.int64)

    unary = tl.load(unary_ptr + position * TOP_K + k, mask=k_mask, other=0.0)
    hidden = tl.load(hidden_ptr + position * RANK + r, mask=r_mask, other=0.0)
    mask = k_mask[:, None] & r_mask[None, :]
    predecessors = tl.load(
        predecessor_ptr + predecessor_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    successors = tl.load(
        successor_ptr + candidate_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    weighted = predecessors.to(tl.float32) * hidden[None, :].to(tl.float32)
    edges = tl.dot(weighted.to(successors.dtype), tl.trans(successors))
    tl.store(
        output_ptr + (position * TOP_K + k[:, None]) * TOP_K + k[None, :],
        unary[None, :].to(tl.float32) + edges.to(tl.float32),
        mask=k_mask[:, None] & k_mask[None, :],
    )


def _score_edges_output(candidate_ids: torch.Tensor) -> torch.Tensor:
    num_reqs, steps, top_k = candidate_ids.shape
    return candidate_ids.new_empty((num_reqs, steps, top_k, top_k), dtype=torch.float32)


def dflash2_score_edges_impl(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    output = _score_edges_output(candidate_ids)
    num_reqs, steps, top_k = candidate_ids.shape
    if num_reqs * steps == 0:
        return output
    vocab_size, rank = predecessor_table.shape
    _dflash2_score_edges_kernel[(num_reqs * steps,)](
        predecessor_table,
        successor_table,
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_token_ids,
        output,
        anchor_token_ids.stride(0),
        vocab_size,
        NUM_STEPS=steps,
        TOP_K=top_k,
        RANK=rank,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        BLOCK_R=max(16, triton.next_power_of_2(rank)),
        num_warps=4,
    )
    return output


def dflash2_score_edges_fake(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    return _score_edges_output(candidate_ids)


direct_register_custom_op(
    op_name="dflash2_score_edges",
    op_func=dflash2_score_edges_impl,
    fake_impl=dflash2_score_edges_fake,
)


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    if candidate_ids.is_cuda:
        return torch.ops.vllm.dflash2_score_edges(
            predecessor_table,
            successor_table,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
        )
    return _score_edges_reference(
        predecessor_table,
        successor_table,
        candidate_ids,
        unary_logits,
        hidden,
        anchor_token_ids,
        top_k,
    )


def _score_edges_reference(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    # A request still in chunked prefill anchors on its next prompt token, which
    # can lie past the draft vocabulary (an audio placeholder, say). Its draft is
    # discarded, so only keep the codebook lookup in range.
    anchor_token_ids = anchor_token_ids.clamp(0, predecessor_table.shape[0] - 1)
    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits.float()[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


@support_torch_compile
class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        return _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
        )


class DFlash2Qwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        draft_config = self.config.dflash_config
        self.input_embedding_scale = float(
            draft_config.get("input_embedding_scale", 1.0)
        )
        # Without its own tag the selector shares the draft head's compile cache.
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(draft_config["selector_rank"]),
                top_k=int(draft_config["selector_top_k"]),
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().embed_input_ids(input_ids) * self.input_embedding_scale


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    # The speculator this is a draft model of (see SpeculativeDraftModel).
    speculator_config_class = DFlash2SpeculatorConfig

    model_cls = DFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        draft_config = self.config.dflash_config
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        # Candidates index the selector codebooks, which have the draft's
        # vocabulary; the target's vocabulary can be larger.
        self.candidate_logits_processor = LogitsProcessor(
            min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=softcap if softcap > 0 else None,
        )
        from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
            enable_qwen4_exp_low_latency_gemm,
        )

        enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype)
        _draft_w8_body(self)  # [draftw8-body] opt-in, see below

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dv = _draft_vocab_topk(self, hidden_states)  # [draft-vocab] opt-in, see below
        if dv is not None:
            return dv
        head = _draft_w8_head(self)  # [draftw8] opt-in, see below
        return self.candidate_logits_processor.get_top_k_tokens(
            head if head is not None else self.lm_head,
            hidden_states,
            self.model.candidate_selector.top_k,
        )


EntryClass = DFlash2Qwen3ForCausalLM


# From lulakien/qwen4-35b-a3b-2x3090 (Apache-2.0), commit 40e5cb2, patches/draftw8 (draft head + trimmed vocab; the int8 drafter body is a local port, see [draftw8-body]).
# sm86 patch (opt-in, QWEN4_DRAFT_HEAD_W8=1): the drafter scores its candidates through a private
# int8 per-channel copy of the shared bf16 lm_head (Triton W8A16 GEMV). Only the proposals change;
# the target verifies every token with its own bf16 head, so outputs keep the target distribution.
_DRAFT_W8 = __import__("os").environ.get("QWEN4_DRAFT_HEAD_W8", "0") == "1"


class _W8HeadMethod:
    def __init__(self, q: torch.Tensor, s: torch.Tensor, fallback):
        self.q, self.s, self.fallback = q, s, fallback

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm.models.qwen4_exp.nvidia.draftw8 import w8_gemm as _w8

        if bias is None and x.dim() == 2 and x.shape[0] <= _w8.MAX_M and x.dtype == torch.bfloat16:
            return _w8.w8_gemm(x.contiguous(), self.q, self.s)
        return self.fallback.apply(layer, x, bias)


def _draft_w8_head(model: torch.nn.Module):
    if not _DRAFT_W8 or __import__("os").environ.get("QWEN4_DRAFT_VOCAB"):
        return None  # [draft-vocab] replaces the full int8 copy (large-M fallback uses the bf16 head)
    head = model.__dict__.get("_w8_head")
    if head is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # quantize eagerly first; never inside graph capture
        import copy
        from vllm.models.qwen4_exp.nvidia.draftw8 import w8_gemm as _w8

        lm = model.lm_head
        q, s = _w8.quantize(lm.weight.data)
        head = copy.copy(lm)  # shallow: shares the bf16 parameters, gets its own quant_method
        head.quant_method = _W8HeadMethod(q, s, lm.quant_method)
        object.__setattr__(model, "_w8_head", head)
        __import__("logging").getLogger(__name__).warning(
            "DFlash2 draft lm_head: int8 W8A16 copy %s (%.0f MB)", tuple(q.shape), q.numel() / 1e6
        )
    return head


# [draft-vocab] sm86 patch (opt-in, QWEN4_DRAFT_VOCAB): candidates are the top-k of a trimmed vocabulary scored by a
# replicated int8 head (/draftw8/draft_vocab.py); no vocab-parallel top-k gather. Value post-processing (scale,
# soft cap) is the same as LogitsProcessor.get_top_k_tokens. Only proposals change; the target verifies every token.
def _draft_vocab_topk(model: torch.nn.Module, hidden_states: torch.Tensor):
    if not __import__("os").environ.get("QWEN4_DRAFT_VOCAB"):
        return None
    from vllm.models.qwen4_exp.nvidia.draftw8 import draft_vocab as _dv
    from vllm.model_executor.layers.logits_processor import _topk

    lp = model.candidate_logits_processor
    res = _dv.topk_ids(model, hidden_states, lp.org_vocab_size, "DFlash2", model.model.candidate_selector.top_k, _topk)
    if res is None:
        return None
    ids, values = res
    values = values.float()
    if lp.scale != 1.0:
        values = values * lp.scale
    if lp.soft_cap is not None:
        values = torch.tanh(values / lp.soft_cap) * lp.soft_cap
    return ids, values


# [draftw8-body] (opt-in, QWEN4_DRAFT_BODY_W8=1), after lulakien/qwen4-35b-a3b-2x3090 40e5cb2 patches/draftw8
# _draft_w8_body. Theirs runs on their w8dense/skinny86 overlays, which this fork does not carry, so this is a
# self-contained port on draftw8/w8_gemm: the drafter's own dense projections (decoder layers, fc, selector)
# keep their bf16 weight and get an int8 per-output-channel copy. Rows <= w8_gemm.MAX_M (decode / verify
# batches) run the Triton W8A16 GEMM over half the bytes; larger batches (prefill context) keep the bf16 path
# (the sm80 skinny / cuBLAS GEMM). qkv_proj is left alone: the fused context-K/V GEMM reads its raw weight.
# Only the proposals change: the target verifies every token, so outputs keep the target distribution.
def _qwen4_draft_w8_linear(
    x: torch.Tensor, weight: torch.Tensor, q: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    from vllm.models.qwen4_exp.nvidia.draftw8 import w8_gemm as _w8

    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    if 1 <= m <= _w8.MAX_M and x2.dtype == torch.bfloat16:
        out = _w8.w8_gemm(x2.contiguous(), q, s)
    else:
        out = torch.ops.vllm.qwen4_exp_low_latency_gemm(x2, weight)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def _qwen4_draft_w8_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, q: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_draft_w8_linear",
    op_func=_qwen4_draft_w8_linear,
    fake_impl=_qwen4_draft_w8_linear_fake,
)


def _w8_body_process(self, layer: nn.Module) -> None:
    from vllm.models.qwen4_exp.nvidia.draftw8 import w8_gemm as _w8

    self.inner.process_weights_after_loading(layer)
    q, s = _w8.quantize(layer.weight.data)
    layer.w8_q = nn.Parameter(q, requires_grad=False)
    layer.w8_s = nn.Parameter(s, requires_grad=False)


def _w8_body_apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    if getattr(layer, "w8_q", None) is None:
        return self.inner.apply(layer, x, bias)
    out = torch.ops.vllm.qwen4_draft_w8_linear(x, layer.weight, layer.w8_q, layer.w8_s)
    return out if bias is None else out + bias


def _w8_body_method_cls():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class _W8BodyMethod(UnquantizedLinearMethod):
        """Wraps the layer's bf16 method (kept for large batches) and adds the int8 copy after loading.
        A QuantizeMethodBase subclass, so the loader calls process_weights_after_loading on it."""

        def __init__(self, inner):
            self.inner = inner

        process_weights_after_loading = _w8_body_process
        apply = _w8_body_apply

    return _W8BodyMethod


def _draft_w8_body(model: torch.nn.Module) -> None:
    if __import__("os").environ.get("QWEN4_DRAFT_BODY_W8", "0") != "1":
        return
    import logging

    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    cls = _w8_body_method_cls()
    names = []
    for name, child in model.named_modules():
        w = getattr(child, "weight", None)
        if (
            isinstance(child, LinearBase)
            and not name.endswith("qkv_proj")
            and isinstance(child.quant_method, UnquantizedLinearMethod)
            and w is not None
            and w.dim() == 2
            and w.dtype == torch.bfloat16
        ):
            child.quant_method = cls(child.quant_method)
            names.append(f"{name}{tuple(w.shape)}")
    logging.getLogger(__name__).warning(
        "DFlash2 draft body W8: int8 W8A16 copy on %d linear modules: %s", len(names), ", ".join(names)
    )
