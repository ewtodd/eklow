#!/usr/bin/env bash
# Round 4 measurements, two holds.  PART 1: the step's stages at 1 and 2 rows with the head and the step's start itemized.
# PART 2: the MTP draft's head over the first N ids (EKLOW_MTP_VOCAB = 0, 32768, 65536; accept at k = 1 over 4 prompts, tokens a verify and ms a step).
#   tools/bench/qwen4-round4.sh PART OUT
set -e
part=${1:?}; out=${2:?}; mkdir -p "$out"
export M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
if [ "$part" = 1 ]; then
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'
  export EKLOW_PLACEMENT_FREE_MB=8870
  for r in 1 2; do
    EKLOW_STEP_TIMING=1 ./build/eklow-engine-run-qwen4 --model $M --q0 $HOME/qwen4/q0/long --logits 64 --experts $HOME/qwen4/profile-real.json --cpu-threads 8 --qsa --chunk 4096 --kv-pool 70000 --gen 31 --gen-chunk $r --profile > $out/rows$r.txt 2>&1
  done
' || true
else
flock "$HOME/eklow-perf/gpu.lock" timeout 900 nix develop path:. -c bash -c '
  out='$out'
  export EKLOW_PLACEMENT_FREE_MB=8870
  for v in 0 32768 65536 0 32768 65536; do
    echo "vocab $v" >> $out/vocab.txt
    EKLOW_MTP_VOCAB=$v ./build/eklow-engine-mtp-qwen4 accept --model $M --ids $HOME/qwen4/ids/gsm8k-00.ids,$HOME/qwen4/ids/gsm8k-01.ids,$HOME/qwen4/ids/house-01.ids,$HOME/qwen4/ids/house-02.ids --ks 1 --max 200 --pool 70000 --experts $HOME/qwen4/profile-real.json 2>&1 | grep TOTAL >> $out/vocab.txt
  done
' || true
fi
