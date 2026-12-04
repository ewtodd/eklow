#!/usr/bin/env bash
# One hold of the card's lock (at most 10 minutes) for several measurements: the decode kernels' bench and interleaved A/Bs of engine options.
#   tools/bench/qwen4-session.sh OUTDIR
set -e
out=${1:?out dir}; mkdir -p "$out"
flock "$HOME/eklow-perf/gpu.lock" timeout 600 bash -c '
  out=$1
  nix develop path:. -c ./build/eklow-decode-bench hc > $out/hc.txt 2>&1 || true
  NOLOCK=1 tools/bench/qwen4-decode-ab.sh long up4,route_pack 4 > $out/ab-up4-route.txt 2>&1 || true
  NOLOCK=1 tools/bench/qwen4-decode-ab.sh long q8_threads,hc_fuse,shared_early,up4,route_pack 4 > $out/ab-all.txt 2>&1 || true
' _ "$out"
