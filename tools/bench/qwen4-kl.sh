#!/usr/bin/env bash
# Q0 `tools` (chunks 128, 256, 512) for configurations of the decode options, in one hold of the card's lock (keep it to 3-4 configurations):
#   tools/bench/qwen4-kl.sh OUTDIR CONFIG...
# CONFIG: base (qwen4/opt-qsa's own build, ~/eklow-wt-qwen4-opt-qsa), off (every option off), on (the defaults), or an option name (hc_fuse shared_early
# q8_threads route_pack up4): that one on alone, the rest off.
set -e
out=${1:?}; shift; mkdir -p "$out"
export PROFILE THREADS
flock "$HOME/eklow-perf/gpu.lock" timeout 900 nix develop path:. -c bash -c '
  out='$out'; shift_args="$@"
  M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  OFF=-hc_fuse,-shared_early,-q8_threads,-route_pack,-up4
  for cfg in '"$*"'; do
    bin=./build/eklow-engine-run-qwen4; env=
    case $cfg in
      base) bin=$HOME/eklow-wt-qwen4-opt-qsa/build/eklow-engine-run-qwen4 ;;
      off) env=$OFF ;;
      on) env= ;;
      *) env=$OFF,+$cfg ;;
    esac
    for c in 128 256 512; do
      EKLOW_Q4_OPT=$env $bin --model $M --q0 $HOME/qwen4/q0/tools --logits 64 --experts ${PROFILE:-$HOME/qwen4/profile-real.json} --cpu-threads ${THREADS:-8} --qsa --chunk $c --gen 40 > $out/$cfg-$c.txt 2>&1
    done
  done
' || true
