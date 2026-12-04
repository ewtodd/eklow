#!/usr/bin/env bash
# One hold of the lock: the host's time per stage in a decode step (EKLOW_HOST_PROFILE, no waits), the host's waits (EKLOW_STEP_TIMING), and the
# options' A/B on the merged tree.   tools/bench/qwen4-session2.sh OUTDIR
set -e
out=${1:?out}; mkdir -p "$out"
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  R="./build/eklow-engine-run-qwen4 --model $M --q0 $HOME/qwen4/q0/long --logits 64 --experts $HOME/qwen4/profile-real.json --cpu-threads 8 --qsa --chunk 4096 --kv-pool 70000"
  export EKLOW_PLACEMENT_FREE_MB=8870
  EKLOW_HOST_PROFILE=1 $R --gen 31 --profile > $out/hostprof.txt 2>&1
  EKLOW_STEP_TIMING=1 $R --gen 31 > $out/steptiming.txt 2>&1
  NOLOCK=1 tools/bench/qwen4-decode-ab.sh long q8_threads,hc_fuse,shared_early,up4,route_pack 4 > $out/ab-all.txt 2>&1
' || true
