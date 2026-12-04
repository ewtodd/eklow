#!/usr/bin/env bash
# Stage times of a decode step by the rows of the step (1, 2, 3, 4; chunks the decode path takes), in one hold of the lock: --profile waits at each mark.
#   tools/bench/qwen4-rows.sh OUTDIR
set -e
out=${1:?out}; mkdir -p "$out"
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  export EKLOW_PLACEMENT_FREE_MB=8870
  for r in 1 2 3 4; do
    EKLOW_STEP_TIMING=1 ./build/eklow-engine-run-qwen4 --model $M --q0 $HOME/qwen4/q0/long --logits 64 --experts $HOME/qwen4/profile-real.json --cpu-threads 8 --qsa --chunk 4096 --kv-pool 70000 --gen 31 --gen-chunk $r --profile > $out/rows$r.txt 2>&1
  done
' || true
