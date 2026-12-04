#!/usr/bin/env bash
# One hold: the hyper-connection mix at 1-4 rows (eklow-decode-bench hc), its test, and the stage times by rows 1-4.   tools/bench/qwen4-session3.sh OUT
set -e
out=${1:?}; mkdir -p "$out"
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  ./build/eklow-decode-bench hc > $out/hc-bench.txt 2>&1
  ./build/eklow-hc-test > $out/hc-test.txt 2>&1
  M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  export EKLOW_PLACEMENT_FREE_MB=8870
  for r in 1 2 3 4; do
    ./build/eklow-engine-run-qwen4 --model $M --q0 $HOME/qwen4/q0/long --logits 64 --experts $HOME/qwen4/profile-real.json --cpu-threads 8 --qsa --chunk 4096 --kv-pool 70000 --gen 31 --gen-chunk $r --profile > $out/rows$r.txt 2>&1
  done
' || true
