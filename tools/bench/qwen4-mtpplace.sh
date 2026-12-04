#!/usr/bin/env bash
# The MTP block's experts on the card or not: eklow-engine-mtp-qwen4 accept at k = 1, 2 with the profile as it is and with its layer-40 row, alternating, one hold.
#   tools/bench/qwen4-mtpplace.sh OUT PROFILE_WITHOUT PROFILE_WITH
set -e
out=${1:?}; a=${2:?}; b=${3:?}
flock "$HOME/eklow-perf/gpu.lock" timeout 600 nix develop path:. -c bash -c '
  out='$out'; a='$a'; b='$b'
  M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  export EKLOW_PLACEMENT_FREE_MB=8870 EKLOW_PLACEMENT_LOG=1
  : > $out
  for r in 1 2; do for p in $a $b; do
    echo "profile $p" >> $out
    ./build/eklow-engine-mtp-qwen4 accept --model $M --ids $HOME/qwen4/ids/gsm8k-00.ids,$HOME/qwen4/ids/gsm8k-01.ids --ks 1,2 --max 200 --pool 70000 --experts $p 2>&1 | grep -E "TOTAL|engine up|layer 40" >> $out
  done; done
' || true
