# From lulakien/qwen4-35b-a3b-2x3090 (Apache-2.0), commit 40e5cb2, patches/draftw8/draft_vocab.py
"""[draft-vocab] trimmed int8 draft head for the MTP and DFlash2 drafters (sm86 patch, opt-in).

QWEN4_DRAFT_VOCAB=<.npy of token ids, most frequent first> (tools/draft_vocab.py builds it),
QWEN4_DRAFT_VOCAB_K (default 98304), QWEN4_DRAFT_VOCAB_EXTRA (comma-separated ids always kept; the added/special
tokens come from <order>_special.txt next to the .npy), QWEN4_DRAFT_VOCAB_SHARD (default 1: split the trimmed rows evenly over the TP ranks; 0: every rank holds
all of them).

The drafter scores only those tokens, through an int8 per-channel copy of the matching rows of the shared lm_head.
Sharded, each rank scores an equal, contiguous slice of the ascending id list and only the small per-slice results
are gathered (draft logits over the trimmed vocab for MTP, top-k pairs for DFlash2), instead of a 124K-row vocab
shard plus a full-vocab gather. Tokens outside the set are never proposed. Only proposals change: the target
verifies every token with its own bf16 head, so outputs keep the target distribution exactly. Ids stay ascending
across the slices, so argmax/top-k ties resolve to the lowest token id, as over the full vocabulary.
"""
import logging
import os

import numpy as np
import torch

from . import w8_gemm as _w8

PATH = os.environ.get("QWEN4_DRAFT_VOCAB", "")
K = int(os.environ.get("QWEN4_DRAFT_VOCAB_K", "98304"))
SHARD = os.environ.get("QWEN4_DRAFT_VOCAB_SHARD", "1") == "1"
_log = logging.getLogger(__name__)


class _State:
    __slots__ = ("q", "s", "ids", "tp", "rank", "chunk")


def state(model: torch.nn.Module, vocab: int, what: str):
    """Built once, eagerly, on every TP rank (it all-gathers the selected rows, so all ranks call it in the same
    step: they run the same program)."""
    st = model.__dict__.get("_dv")
    if st is not None or not PATH:
        return st
    if torch.cuda.is_current_stream_capturing():
        return None
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    world = tp.world_size if SHARD else 1
    lm = model.lm_head
    order = np.load(PATH).astype(np.int64)
    order = order[(order >= 0) & (order < vocab)]
    extra = [int(t) for t in os.environ.get("QWEN4_DRAFT_VOCAB_EXTRA", "").split(",") if t.strip()]
    side = os.path.splitext(PATH)[0] + "_special.txt"  # added/special tokens written by tools/draft_vocab.py
    if os.path.exists(side):
        extra += [int(t) for t in open(side).read().replace("\n", ",").split(",") if t.strip()]
    keep = set(order[:K].tolist()) | {t for t in extra if 0 <= t < vocab}
    nxt, fill = K, 0
    # equal slices of a multiple of 8 tokens (16 bytes of bf16 logits per row: the host all-gather path needs
    # 16-byte multiples, otherwise the gather falls back to NCCL); top up with the next most frequent tokens
    while len(keep) % (max(world, 1) * 8):
        if nxt < len(order):
            keep.add(int(order[nxt]))
            nxt += 1
        else:  # past the ranked list: lowest unused ids
            while fill in keep:
                fill += 1
            keep.add(fill)
    ids = np.array(sorted(keep), dtype=np.int64)
    n, dev, w = len(ids), lm.weight.device, lm.weight.data
    lo, hi = lm.shard_indices.org_vocab_start_index, lm.shard_indices.org_vocab_end_index
    local = torch.from_numpy(ids[(ids >= lo) & (ids < hi)] - lo).to(dev)  # this vocab shard's selected rows
    st = _State()
    st.tp, st.rank = world, (tp.rank_in_group if world > 1 else 0)
    st.chunk = n // world
    c0, c1 = st.rank * st.chunk, (st.rank + 1) * st.chunk  # my slice of the ascending id list
    # Per-row int8 quantization commutes with moving rows, so rows are quantized where they live and only int8 rows
    # travel, in pieces of P rows: the memory-profiling pass that builds this sees a ~50 MB peak, not GBs.
    P = 8192
    if tp.world_size > 1:
        cnts = tp.all_gather(torch.tensor([local.numel()], device=dev, dtype=torch.int64), dim=0).tolist()
    else:
        cnts = [local.numel()]
    offs = [sum(cnts[:r]) for r in range(len(cnts))]  # vocab shards are ascending id ranges
    me = tp.rank_in_group if tp.world_size > 1 else 0
    qs, ss = [], []
    for p in range(0, n, P):
        e = min(p + P, n)
        a, b = max(p, offs[me]), min(e, offs[me] + cnts[me])
        pq = torch.zeros((e - p, w.shape[1]), dtype=torch.int8, device=dev)
        ps = torch.zeros((e - p,), dtype=torch.float32, device=dev)
        if a < b:
            pq[a - p:b - p], ps[a - p:b - p] = _w8.quantize(w.index_select(0, local[a - offs[me]:b - offs[me]]))
        if tp.world_size > 1:
            gq = tp.all_gather(pq, dim=0).view(tp.world_size, e - p, -1)
            gs = tp.all_gather(ps, dim=0).view(tp.world_size, e - p)
            for r in range(tp.world_size):
                ra, rb = max(p, offs[r]), min(e, offs[r] + cnts[r])
                if ra < rb and r != me:
                    pq[ra - p:rb - p], ps[ra - p:rb - p] = gq[r, ra - p:rb - p], gs[r, ra - p:rb - p]
            del gq, gs
        ka, kb = max(p, c0), min(e, c1)
        if ka < kb:
            qs.append(pq[ka - p:kb - p].clone())
            ss.append(ps[ka - p:kb - p].clone())
        del pq, ps
    assert sum(cnts) == n, (cnts, n)
    st.q, st.s = torch.cat(qs).contiguous(), torch.cat(ss).contiguous()
    assert st.q.shape[0] == st.chunk, (tuple(st.q.shape), st.chunk)
    st.ids = torch.from_numpy(ids).to(dev)
    object.__setattr__(model, "_dv", st)
    _log.warning("%s draft vocab: %d of %d tokens, int8 head slice %s per rank (%s, %.0f MB)", what, len(ids), vocab,
                 tuple(st.q.shape), "sharded" if world > 1 else "replicated", st.q.numel() / 1e6)
    return st


def _local(model, hidden_states, vocab, what):
    if not PATH:
        return None, None
    st = state(model, vocab, what)  # build on the first (eager) call whatever its shape, so graphs capture this path
    if st is None or hidden_states.dim() != 2 or hidden_states.dtype != torch.bfloat16 \
            or not 1 <= hidden_states.shape[0] <= _w8.MAX_M:
        return st, None
    return st, _w8.w8_gemm(hidden_states.contiguous(), st.q, st.s)


def logits(model: torch.nn.Module, hidden_states: torch.Tensor, vocab: int, what: str):
    """[M, n] bf16 draft logits over the trimmed vocab (columns = ascending ids), or None."""
    st, loc = _local(model, hidden_states, vocab, what)
    if loc is None:
        return None
    if st.tp > 1:
        from vllm.distributed import tensor_model_parallel_all_gather
        loc = tensor_model_parallel_all_gather(loc, dim=-1)
    return loc


def argmax_ids(model, hidden_states, vocab, what):
    small = logits(model, hidden_states, vocab, what)
    return None if small is None else model.__dict__["_dv"].ids[small.argmax(dim=-1)]


def topk_ids(model, hidden_states, vocab, what, k, topk_fn):
    """(ids int64 [M, k], raw values [M, k]) over the trimmed vocab, or None. Sharded: local top-k per slice, then
    the k pairs of every rank are gathered and reduced (as LogitsProcessor.get_top_k_tokens does per vocab shard)."""
    st, loc = _local(model, hidden_states, vocab, what)
    if loc is None:
        return None
    values, idx = topk_fn(loc, k)
    idx = idx.to(torch.int64) + st.rank * st.chunk
    if st.tp > 1:
        from vllm.distributed import tensor_model_parallel_all_gather
        values = tensor_model_parallel_all_gather(values, dim=-1)
        idx = tensor_model_parallel_all_gather(idx, dim=-1)
        values, sel = topk_fn(values, k)
        idx = idx.gather(-1, sel.to(torch.int64))
    return st.ids[idx], values
