#!/usr/bin/env bash
# The acceptance run of the host reference on the tiny qwen4exp: forward over the oracle's 1,280 tokens, compared with
# llama.cpp's dumps tensor by tensor, then the routing check.
#
#   tools/ref_host/check_tiny.sh [OUT_DIR]
#
# Needs tools/ref_host/build.sh to have run, and nix for numpy. Dumps go under the data folder, not /tmp.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data=/home/e-play/Software/eklow-data/flash-next/tiny
out="${1:-$data/ref-host/run}"
py=(nix shell --impure --expr 'with import <nixpkgs> {}; python3.withPackages (p: [p.numpy])' -c python)

"$root/build/ref-host/eklow-ref-host" --model "$data/tiny-qwen4exp.gguf" --out "$out" \
  --tokens-json "$data/oracle/tokens.json" --tensors all
"${py[@]}" "$root/tools/ref/compare_dumps.py" "$data/oracle" "$out" | tee "$out/compare.txt"
"${py[@]}" "$root/tools/ref_host/check_topk.py" "$data/oracle" "$out"
# compare_dumps.py prints nan for the two tensors that hold -inf on both sides; this checks them with the -inf positions exact
"${py[@]}" "$root/tools/ref_host/check_masked.py" "$data/oracle" "$out"

# the dequantizers, on hand-made blocks and against gguf-py on random ones, and the tiny model read from two shards
"$root/build/ref-host/eklow-ref-host-dequant-test" --tiny "$data/tiny-qwen4exp.gguf"
pyq=(nix shell --impure --expr 'with import <nixpkgs> {}; python3.withPackages (p: [p.numpy p.pyyaml p.tqdm])' -c python)
"${pyq[@]}" "$root/tools/ref_host/dequant_check.py"
