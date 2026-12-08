#!/bin/bash
# Build the production overlay from a commit of this repo.
# Usage: docker/hagane/overlay/build.sh [commit] [tag] [base]
#   commit  default HEAD
#   tag     default vllm-kp-sm80:937ab3837e-lk-df2b-lmcw-hsr-lmw8-kv4-pfs
#   base    default vllm-kp-sm80:937ab3837e-lk-df2b-lmcw (built from docker/hagane/Dockerfile)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
commit=${1:-HEAD}
tag=${2:-vllm-kp-sm80:937ab3837e-lk-df2b-lmcw-hsr-lmw8-kv4-pfs}
base=${3:-vllm-kp-sm80:937ab3837e-lk-df2b-lmcw}
ctx=$(mktemp -d)
trap 'rm -rf -- "${ctx:?}"' EXIT
cp "$here/Dockerfile" "$here/files.txt" "$ctx/"
while read -r f; do
  [ -n "$f" ] || continue
  mkdir -p "$ctx/files/$(dirname "$f")"
  git -C "$here" show "$commit:$f" > "$ctx/files/$f"
done < "$here/files.txt"
docker build --build-arg "BASE=$base" -t "$tag" "$ctx"
