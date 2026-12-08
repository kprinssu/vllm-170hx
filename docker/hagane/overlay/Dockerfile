# Hagane production qwen4 image: the base built from ../Dockerfile plus the Python files in
# files.txt, taken from this branch by build.sh. Python only (no native code), so it layers onto
# the base without a vLLM rebuild:
#   host-staged PP transport (VLLM_PP_TRANSPORT=host_staged), int8 lm_head (QWEN4_LMHEAD_W8=1),
#   NVFP4 KV cache on sm80 (--kv-cache-dtype nvfp4), PP prefill block split
#   (VLLM_PP_PREFILL_BLOCK_SPLIT=1).
# The opt-in fused HC mix (QWEN4_HCFUSE, hcfuse.py) is not part of production and is left out.
ARG BASE=vllm-kp-sm80:937ab3837e-lk-df2b-lmcw
FROM ${BASE}
COPY files/vllm/ /usr/local/lib/python3.14/dist-packages/vllm/
COPY files.txt /tmp/overlay-files.txt
RUN cd /usr/local/lib/python3.14/dist-packages \
 && python3 -m py_compile $(cat /tmp/overlay-files.txt) \
 && rm /tmp/overlay-files.txt
