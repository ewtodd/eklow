#!/usr/bin/env bash
# Qwen 4 through eklow-server in production's shape (side models, --mtp --mtp-k 1, --mmproj, the K/V pool of 300k), under the card's lock for at
# most 10 minutes, with qwen4_decode.py's house-shaped requests (a cold document prompt of --kb KB, then cached repeats; temperature 1). The
# per-request lines of OUT/serve.log give the prefill rate of the cold one and the decode rate (with the draft's tokens a verify) of the others.
# Run on fiona from the tree's directory:
#   [ENV=VALUE ...] tools/bench/qwen4-server.sh OUT [KB, default 40] [extra eklow-server flags]
set -e
out=${1:?out dir}; kb=${2:-40}; shift 2 || shift $#
mkdir -p "$out"
N=/nix/store
flock "$HOME/eklow-perf/gpu.lock" timeout 600 bash -c '
  out=$1; kb=$2; shift 2
  nix develop path:. -c ./build/eklow-server --model ~/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b --host 127.0.0.1 --port 18081 --slots 2 \
    --kv-pool 300000 --expert-profile ~/qwen4/profile-real.json \
    --embed-model '$N'/rxga3ywxisxmvmblmaqd9i40cr472wfr-embeddinggemma-2-Q8_0.gguf --embed-port 18082 --embed-alias embeddinggemma-2 \
    --embed-mmproj '$N'/ns0n6xhg02xrc8q5dqv6ck25yavlvm4v-mmproj-embeddinggemma-2-Q8_0.gguf --image-tokens 280 \
    --rerank-model '$N'/17qpgics2af89fglcgm3pf23wyvfvkra-qwen3-reranker-0.6b-q8_0.gguf --rerank-port 18085 --rerank-alias qwen3-reranker-0.6b --rerank-max-tokens 4096 \
    --mtp --mtp-k 1 --mmproj ~/qwen4/gguf/mmproj-F16.gguf --image-max-tokens 1024 "$@" >"$out/serve.log" 2>&1 &
  srv=$!
  trap "kill $srv 2>/dev/null; wait $srv 2>/dev/null" EXIT
  for i in $(seq 300); do curl -sf localhost:18081/health >/dev/null && break; sleep 1; done
  nix develop path:. -c python3 tools/bench/qwen4_decode.py --url http://127.0.0.1:18081 --doc ~/eklow-bench/data/doc-32768.txt --kb "$kb" --n "${NREQ:-6}" | tee "$out/decode.txt"
' _ "$out" "$kb" "$@"
grep "eklow-server:" "$out/serve.log" > "$out/startup.txt" || true
grep -E "request chatcmpl" "$out/serve.log" > "$out/requests.txt" || true
