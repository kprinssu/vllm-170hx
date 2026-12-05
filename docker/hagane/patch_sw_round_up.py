"""LMCache 0.5.9: round a sub-chunk sliding window up to whole engine blocks.

vLLM can pick a KV block size that does not divide a drafter's sliding window
(DFlash2 on Qwen4: window 2048, block 1152 under Mamba alignment), and
KVLayerGroupsManager then refused the group. Storing the window rounded up to
whole blocks keeps a superset of the KV the window needs, so loads stay
correct. Usage: python3 patch_sw_round_up.py <lmcache package dir>
"""
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "v1/common/kv_layer_groups.py"
src = path.read_text()
old = "            sw_size_tokens = info.sw_size_tokens if info is not None else -1\n"
new = (
    "            sw_size_tokens = info.sw_size_tokens if info is not None else -1\n"
    "            # [hagane] Round a sub-chunk window up to whole engine blocks: the\n"
    "            # stored KV is then a superset of what the window needs.\n"
    "            if (\n"
    "                0 < sw_size_tokens < lmcache_tokens_per_chunk\n"
    "                and tokens_per_block > 0\n"
    "                and sw_size_tokens % tokens_per_block != 0\n"
    "            ):\n"
    "                rounded = -(-sw_size_tokens // tokens_per_block) * tokens_per_block\n"
    "                logger.info(\n"
    "                    'group %d: sliding window %d rounded up to %d '\n"
    "                    '(tokens_per_block %d)', group_idx, sw_size_tokens,\n"
    "                    min(rounded, lmcache_tokens_per_chunk), tokens_per_block)\n"
    "                sw_size_tokens = min(rounded, lmcache_tokens_per_chunk)\n"
)
if "[hagane] Round a sub-chunk window" in src:
    print("already patched")
    sys.exit(0)
if src.count(old) != 1:
    sys.exit(f"anchor found {src.count(old)} times in {path}")
path.write_text(src.replace(old, new))
print(f"patched {path}")
