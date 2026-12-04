#!/usr/bin/env bash
# The kernels of one Qwen 4 decode step on the card (EKLOW_TRACE: a timestamp after every kernel and copy, by the Level Zero tracing layer),
# engine level, production placement. From the tree's directory on fiona:
#   tools/bench/qwen4-trace.sh CASE ROWS [extra eklow-engine-run-qwen4 arguments]     (ROWS 1: plain decode; 2: a verify block of 2 rows)
set -e
TRACE=${TRACE-1}
case_=${1:?case}; rows=${2:?rows}; shift 2 || shift $#
M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
env ${TRACE:+EKLOW_TRACE=1} EKLOW_PLACEMENT_FREE_MB=${FREE_MB:-8870} flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c ./build/eklow-engine-run-qwen4 --model "$M" \
  --q0 "$HOME/qwen4/q0/$case_" --logits 64 --experts "$HOME/qwen4/profile-real.json" --cpu-threads 8 --qsa --chunk 4096 --kv-pool 70000 \
  --gen 20 --gen-chunk "$rows" "$@"
