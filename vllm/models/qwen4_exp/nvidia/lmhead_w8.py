# SPDX-License-Identifier: Apache-2.0
"""[lmhead-w8] int8 W8A16 copy of the target lm_head for decode / spec-verify batches (opt-in, QWEN4_LMHEAD_W8=1).

The target lm_head (248320 x 2048, bf16, ~1 GB) is read whole on every decode step; on the CMP 170HX the bf16 thin
GEMM takes ~0.49 ms at 4 rows (one user verifying 3 drafts) and 0.6-0.8 ms at 8-16 rows. A per-output-channel
int8 copy (draftw8/w8_gemm, the same quantization the DFlash2 draft head uses) halves the bytes: about half the time at
1-32 rows with the tiles below (swept on the 124-SM card). Larger batches (prefill, many users) keep the bf16 path.

Numerics: symmetric per-row int8 (scale = amax/127), fp32 accumulation, bf16 logits. Against the bf16 head on the
real weights: KL(bf16 || int8) ~3.5e-5 nats per row. Greedy can flip on near-ties, so outputs are not bit-identical
to the bf16 head. The bf16 weight stays loaded (the draft-vocab head is built from it; +0.5 GB on the last stage).

QWEN4_LMHEAD_W8_MAX_M (default 32): largest row count routed to the int8 head."""
import logging
import os

import torch

from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

_log = logging.getLogger(__name__)
ENABLED = os.environ.get("QWEN4_LMHEAD_W8", "0") == "1"
MAX_M = min(64, int(os.environ.get("QWEN4_LMHEAD_W8_MAX_M", "32")))

# (max rows, BN, BK, warps, stages) for N=248320, K=2048 on sm_80 (CMP 170HX). Interleaved A/B on the 124-SM card:
# 128x256 tiles win at 1-8 rows, 128x128 at 9-64; any good tile is 45-58% faster than the bf16 thin GEMM there.
_TILES = (
    (8, 128, 256, 4, 2),
    (32, 128, 128, 4, 2),
    (64, 128, 128, 4, 2),
)


def _tile(m: int):
    for t in _TILES:
        if m <= t[0]:
            return t[1:]
    return _TILES[-1][1:]


class LMHeadW8Method(UnquantizedEmbeddingMethod):
    """Wraps the lm_head's bf16 method; adds the int8 copy after loading and routes small batches to it."""

    def __init__(self, inner: UnquantizedEmbeddingMethod):
        self.inner = inner

    def create_weights(self, *args, **kwargs):
        return self.inner.create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.models.qwen4_exp.nvidia.draftw8 import w8_gemm as _w8

        self.inner.process_weights_after_loading(layer)
        q, s = _w8.quantize(layer.weight.data)
        layer.register_buffer("w8_q", q, persistent=False)
        layer.register_buffer("w8_s", s, persistent=False)
        # compile every tile variant now, so no Triton JIT happens during CUDA-graph capture or serving
        x = torch.zeros((max(MAX_M, 1), q.shape[1]), dtype=layer.weight.dtype, device=q.device)
        for t in _TILES:
            m = min(t[0], MAX_M)
            if m >= 1:
                self._w8(layer, x[:m])
        torch.cuda.synchronize(q.device)
        _log.warning("lm_head W8: int8 copy %s (%.2f GB) for <= %d rows", tuple(q.shape), q.numel() / 2**30, MAX_M)

    @staticmethod
    def _w8(layer, x):
        from vllm.models.qwen4_exp.nvidia.draftw8 import w8_gemm as _w8

        bn, bk, warps, stages = _tile(x.shape[0])
        return _w8.w8_gemm(x, layer.w8_q, layer.w8_s, bn=bn, bk=bk, warps=warps, stages=stages)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if (
            bias is None
            and x.dim() == 2
            and 1 <= x.shape[0] <= MAX_M
            and x.dtype == torch.bfloat16
            and getattr(layer, "w8_q", None) is not None
        ):
            return self._w8(layer, x if x.stride(-1) == 1 else x.contiguous())
        return self.inner.apply(layer, x, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return self.inner.embedding(layer, input_)

    def tie_weights(self, layer, embed_tokens):
        return self.inner.tie_weights(layer, embed_tokens)


def maybe_install(lm_head: torch.nn.Module | None) -> None:
    """Wrap a ParallelLMHead whose method is the plain bf16 one (idempotent; PP stages without the head skip)."""
    qm = getattr(lm_head, "quant_method", None)
    if not ENABLED or qm is None or isinstance(qm, LMHeadW8Method):
        return
    if not isinstance(qm, UnquantizedEmbeddingMethod):
        _log.warning("lm_head W8: not installed, lm_head method is %s", type(qm).__name__)
        return
    lm_head.quant_method = LMHeadW8Method(qm)
