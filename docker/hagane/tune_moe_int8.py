"""Tune vLLM's Triton fused-MoE tiles for int8 W8A8 (per-channel weights,
per-token dynamic activations), the path compressed-tensors W8A8 takes.

vLLM's benchmarks/kernels/benchmark_moe.py has no int8_w8a8 mode (it would time
the bf16 or w8a16 kernel), so this drives the same fused_experts call the
server makes. Usage (one process per GPU, each takes a slice of the M list):
  python3 tune_moe_int8.py --out /out/part0.json --m 1 4 16 ...
"""
import argparse, itertools, json, sys, time

import torch
import triton

import vllm.model_executor.layers.fused_moe as _fm
from vllm.model_executor.layers.fused_moe import fused_experts, fused_topk, override_config
from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config

E, TOPK, K, N = 256, 8, 2048, 512  # Qwen4-35B-A3B: experts, top-k, hidden, moe_intermediate

p = argparse.ArgumentParser()
p.add_argument("--m", type=int, nargs="+", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

torch.manual_seed(0)
dev = "cuda"
w1 = torch.randint(-127, 127, (E, 2 * N, K), dtype=torch.int8, device=dev)
w2 = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=dev)
w1_s = torch.rand(E, 2 * N, 1, dtype=torch.float32, device=dev) * 1e-2
w2_s = torch.rand(E, K, 1, dtype=torch.float32, device=dev) * 1e-2
qc = int8_w8a8_moe_quant_config(w1_s, w2_s, None, None,
                                per_act_token_quant=True, per_out_ch_quant=True)


def space():
    for bm, bn, bk, g, w, s in itertools.product(
            [16, 32, 64, 128, 256], [32, 64, 128, 256], [64, 128, 256],
            [1, 16], [4, 8], [2, 3, 4, 5]):
        yield {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
               "GROUP_SIZE_M": g, "num_warps": w, "num_stages": s}


def bench(M, cfg, iters=20):
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    gating = torch.randn(M, E, dtype=torch.float32, device=dev)

    def run():
        tw, ti, _ = fused_topk(x, gating, TOPK, renormalize=True)
        if cfg is None:
            return fused_experts(x, w1, w2, tw, ti, quant_config=qc)
        with override_config(cfg):
            return fused_experts(x, w1, w2, tw, ti, quant_config=qc)

    run(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for _ in range(10):
                run()
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    lat = []
    for _ in range(iters):
        st.record(); g.replay(); en.record(); en.synchronize()
        lat.append(st.elapsed_time(en) * 1000 / 10)  # us per call
    del g
    lat.sort()
    return sum(lat[: iters // 2]) / (iters // 2)  # mean of the faster half


def default_cfg(M):
    return try_get_optimal_moe_config(w1.shape, w2.shape, TOPK, None, M)


results = {}
for M in args.m:
    t0 = time.time()
    _fm._config = None
    rows = max(1, M * TOPK // E)
    base = bench(M, None)
    best, best_t, tried, failed = None, float("inf"), 0, 0
    for cfg in space():
        # tiles far taller than the rows one expert gets only waste work
        if cfg["BLOCK_SIZE_M"] > max(16, 8 * triton.next_power_of_2(rows)):
            continue
        # int8 operand tiles per pipeline stage must fit in shared memory (166,912 B on sm_80)
        if cfg["num_stages"] * (cfg["BLOCK_SIZE_M"] + cfg["BLOCK_SIZE_N"]) * cfg["BLOCK_SIZE_K"] > 160 * 1024:
            continue
        tried += 1
        try:
            t = bench(M, cfg, iters=10)
        except Exception:
            _fm._config = None  # override_config() does not restore on an exception
            torch.cuda.synchronize()
            failed += 1
            continue
        if t < best_t:
            best, best_t = cfg, t
    best_t = bench(M, best, iters=40)  # re-time the winner with more samples
    base = bench(M, None, iters=40)
    results[M] = {"config": best, "us": round(best_t, 2), "default_us": round(base, 2),
                  "default": default_cfg(M)}
    print(f"M={M:5d} best {best_t:8.1f} us  default {base:8.1f} us  "
          f"x{base / best_t:4.2f}  tried {tried} failed {failed}  {time.time() - t0:5.0f}s  {best}",
          flush=True)
    json.dump(results, open(args.out, "w"), indent=1)
print("TUNE PART DONE", flush=True)
