#!/usr/bin/env bash
# The checks every Qwen 4 change keeps (TASK), in two holds of the card's lock of under 10 minutes each: PART 1 or 2. Run on fiona from the tree's
# directory:  tools/bench/qwen4-checks.sh PART OUTDIR   (1: Q0, hc, experts; 2: MTP check, accept, rows; 3: Q3)
set -e
part=${1:?part}; out=${2:?outdir}; mkdir -p "$out"
export M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf Q=$HOME/qwen4/q0 P=$HOME/qwen4/profile-real.json
if [ "$part" = 1 ]; then
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  R="./build/eklow-engine-run-qwen4 --model $M --logits 64 --experts $P --cpu-threads 8 --qsa --kv-pool 70000"
  $R --q0 $Q/short --chunk 512 --gen 63 > $out/q0-short.txt 2>&1
  EKLOW_Q4_OPT=-hc_fuse,-shared_early,-q8_threads,-route_pack,-up4 $R --q0 $Q/short --chunk 512 --gen 63 > $out/q0-short-off.txt 2>&1
  for c in 128 256 512; do $R --q0 $Q/tools --chunk $c --gen 40 > $out/q0-tools-$c.txt 2>&1; done
  ./build/eklow-hc-test > $out/hc-test.txt 2>&1
  ./build/eklow-moe-qwen4-test --gguf $M --layers 0,10,35 --tokens 1,8,64 --hot 100,50,0 --no-time > $out/moe-test.txt 2>&1
' || true
elif [ "$part" = 2 ]; then
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  ./build/eklow-engine-mtp-qwen4 check --model $M --tokens $Q/short --pool 4096 --experts $P --q0h $Q/short-l_last-39.f32 > $out/mtp-check.txt 2>&1
  EKLOW_MTP_ROUTING_OUT=$out/mtp-routing.json ./build/eklow-engine-mtp-qwen4 accept --model $M --ids $HOME/qwen4/ids/gsm8k-00.ids,$HOME/qwen4/ids/gsm8k-01.ids,$HOME/qwen4/ids/house-01.ids,$HOME/qwen4/ids/house-02.ids --ks 1,2,3 --max 256 --pool 70000 --experts $P > $out/mtp-accept.txt 2>&1
  ./build/eklow-engine-mtp-qwen4 rows --model $M --ids $HOME/qwen4/ids/house-01.ids --ctx 8192 --reps 5 --pool 70000 --experts $P > $out/mtp-rows.txt 2>&1
' || true
else
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  ./build/eklow-engine-q3-qwen4 --model $M --q0 $Q --experts $P --tests straight,two,snapshot,verify > $out/q3.txt 2>&1
  ./build/eklow-engine-q3-qwen4 --model $M --q0 $Q --pool 4096 --experts $P --tests pool > $out/q3-pool.txt 2>&1
' || true
fi
