# vLLM for Hagane: upstream 937ab3837 (Qwen4 MoE) + the Morrowmake CMP 170HX patch queue ported to it
# (branch queue/937ab3837e) + the vllm-sm80 plugin (branch kp/plugin-937ab3837e), on the Qwen4 image
# base (torch 2.14.0, Python 3.14, LMCache 0.5.9 with the per-PP-rank layout patch).
# Native code comes from the upstream precompiled wheel for 937ab3837, so the queue change to
# csrc/quantization/marlin/marlin.cu is not compiled in (W4A16 Marlin only).
FROM qwen4-vllm-lmcache:0.5.9-pp
COPY vllm-src /opt/vllm-src
COPY vllm-sm80 /opt/vllm-sm80
RUN pip install --no-cache-dir setuptools-rust setuptools-scm \
 && pip uninstall -y vllm \
 && cd /opt/vllm-src \
 && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=937ab3837e9b19af5e79681c800e3c2edd3920e5 \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0rc1.dev267+g937ab3837.sm80 \
    pip install --no-cache-dir --no-deps --no-build-isolation . \
 && pip install --no-cache-dir --no-deps /opt/vllm-sm80 \
 && python3 -c "import vllm, vllm_sm80; print(vllm.__version__)"
# Trimmed draft vocabulary for QWEN4_DRAFT_VOCAB (lulakien draftw8 overlay data).
COPY draftw8 /draftw8
# LMCache: round a sub-chunk sliding window up to whole engine blocks (DFlash2 drafter window 2048 vs block 1152).
COPY patch_sw_round_up.py /tmp/patch_sw_round_up.py
RUN python3 /tmp/patch_sw_round_up.py /usr/local/lib/python3.14/dist-packages/lmcache && rm /tmp/patch_sw_round_up.py
# LMCache: per-kv-rank object groups in lookups (PP stages with different groups, e.g. the DFlash2 drafter on the last stage).
COPY patch_pp_rank_windows.py /tmp/patch_pp_rank_windows.py
RUN python3 /tmp/patch_pp_rank_windows.py /usr/local/lib/python3.14/dist-packages/lmcache && rm /tmp/patch_pp_rank_windows.py
