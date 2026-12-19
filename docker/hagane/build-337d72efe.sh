#!/bin/bash
# Build vllm-kp-sm80:337d72efe from this repo (kp/rebase-337d72efe) and the plugin
# worktree (kp/plugin-337d72efe). Usage: docker/hagane/build-337d72efe.sh [plugin_dir] [tag]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
plugin=${1:-$HOME/build/kp-plugin-rebase}
tag=${2:-vllm-kp-sm80:337d72efe}
ctx=$(mktemp -d)
trap 'rm -rf -- "${ctx:?}"' EXIT
cp "$here/Dockerfile.337d72efe" "$ctx/Dockerfile"
# From the repo root: run inside docker/hagane, git archive packs only that subtree.
root=$(git -C "$here" rev-parse --show-toplevel)
git -C "$root" archive --prefix=vllm-src/ HEAD | tar x -C "$ctx"
test -f "$ctx/vllm-src/setup.py"  # guard against packing a subtree again
git -C "$plugin" archive --prefix=vllm-sm80/ HEAD | tar x -C "$ctx"
docker build -t "$tag" "$ctx"
