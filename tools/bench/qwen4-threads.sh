#!/usr/bin/env bash
# The cold experts' thread count (--cpu-threads), engine level, alternating the counts ROUNDS times in one hold of the card's lock (at most 10 minutes):
#   tools/bench/qwen4-threads.sh OUT "8 12 16" [ROUNDS] [FREE_MB]
set -e
out=${1:?out}; counts=${2:?counts}; rounds=${3:-2}; free=${4:-8870}
flock "$HOME/eklow-perf/gpu.lock" timeout 600 bash -c '
  out=$1; counts=$2; rounds=$3; free=$4
  M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  : > $out
  for r in $(seq $rounds); do for n in $counts; do
    echo "threads $n: $(EKLOW_PLACEMENT_FREE_MB=$free nix develop path:. -c ./build/eklow-engine-run-qwen4 --model $M --q0 $HOME/qwen4/q0/long --logits 64 --experts $HOME/qwen4/profile-real.json --cpu-threads $n --qsa --chunk 4096 --kv-pool 70000 --gen 31 2>&1 | grep "median step")" >> $out
  done; done
' _ "$out" "$counts" "$rounds" "$free"
