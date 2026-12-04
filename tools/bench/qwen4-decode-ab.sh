#!/usr/bin/env bash
# Interleaved A/B of Qwen 4 decode options, engine level, on fiona, from the tree's directory (qwen4/opt-decode):
#   tools/bench/qwen4-decode-ab.sh CASE OPTS [ROUNDS] [extra eklow-engine-run-qwen4 arguments]
# CASE long (12k) or deep (33k) of ~/qwen4/q0; OPTS the Engine::Opt names switched (A: off, B: on), e.g. hc_fuse,shared_early (the names:
# hc_fuse shared_early q8_threads route_pack up4 router_fused). One process, one prompt: the snapshot after it, then ROUNDS times the 31 greedy steps with
# the options off, restored, on, restored (median step of each side, and each side's top-1 and KL against llama.cpp's logits).
# Production placement: the experts of ~/qwen4/profile-real.json, as many as fit with production's side models (EKLOW_PLACEMENT_FREE_MB
# stands in for them: 3,559 of 10,496 hot, as eklow-server reports). Holds the card's lock for the run (at most 10 minutes) unless NOLOCK is set
# (a caller that holds it).
set -e
case_=${1:?case}; opts=${2:?opts}; rounds=${3:-4}; shift 3 || shift $#
M=$HOME/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
FREE=${FREE_MB:-8870}
lock=(flock "$HOME/eklow-perf/gpu.lock" timeout 600)
[ -n "$NOLOCK" ] && lock=(timeout 600)
EKLOW_PLACEMENT_FREE_MB=$FREE "${lock[@]}" nix develop path:. -c ./build/eklow-engine-run-qwen4 --model "$M" \
  --q0 "$HOME/qwen4/q0/$case_" --logits 64 --experts "$HOME/qwen4/profile-real.json" --cpu-threads 8 --qsa --chunk 4096 --kv-pool 70000 \
  --gen 31 --ab "$opts" --rounds "$rounds" "$@"
