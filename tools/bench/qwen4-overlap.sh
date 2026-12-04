#!/usr/bin/env bash
# Does the CPU or the card finish last in a layer? (EKLOW_STEP_TIMING: per step, of the layers with cold experts, in how many the CPU's rows were ready after
# the hot and shared experts, and how long they waited otherwise), with the shared expert early and late, one hold.   tools/bench/qwen4-overlap.sh OUT
set -e
out=${1:?}; mkdir -p "$out"
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  export EKLOW_PLACEMENT_FREE_MB=8870
  for o in +shared_early -shared_early; do
    EKLOW_Q4_OPT=$o EKLOW_STEP_TIMING=1 ./build/eklow-engine-run-qwen4 --model $M --q0 $HOME/qwen4/q0/long --logits 64 --experts $HOME/qwen4/profile-real.json --cpu-threads 8 --qsa --chunk 4096 --kv-pool 70000 --gen 31 > $out/overlap$o.txt 2>&1
  done
' || true
