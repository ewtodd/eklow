#!/usr/bin/env bash
# The server in production's shape under one hold of the lock (at most 10 minutes): serve_test_qwen4.py, a large image request and the house-shaped
# decode requests, with the lowest-free-memory log (EKLOW_PLACEMENT_LOG).   tools/bench/qwen4-serve-check.sh OUTDIR [server flags]
set -e
out=${1:?}; shift; mkdir -p "$out"
N=/nix/store
flock "$HOME/eklow-perf/gpu.lock" timeout 900 bash -c '
  out=$1; shift
  EKLOW_PLACEMENT_LOG=1 nix develop path:. -c ./build/eklow-server --model ~/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b --host 127.0.0.1 --port 18081 --slots 2 \
    --kv-pool 300000 --expert-profile ~/qwen4/profile-real.json \
    --embed-model '$N'/rxga3ywxisxmvmblmaqd9i40cr472wfr-embeddinggemma-2-Q8_0.gguf --embed-port 18082 --embed-alias embeddinggemma-2 \
    --embed-mmproj '$N'/ns0n6xhg02xrc8q5dqv6ck25yavlvm4v-mmproj-embeddinggemma-2-Q8_0.gguf --image-tokens 280 \
    --rerank-model '$N'/17qpgics2af89fglcgm3pf23wyvfvkra-qwen3-reranker-0.6b-q8_0.gguf --rerank-port 18085 --rerank-alias qwen3-reranker-0.6b --rerank-max-tokens 4096 \
    --mtp --mtp-k 1 --mmproj ~/qwen4/gguf/mmproj-F16.gguf --image-max-tokens 1024 "$@" >"$out/serve.log" 2>&1 &
  srv=$!
  trap "kill $srv 2>/dev/null; wait $srv 2>/dev/null" EXIT
  for i in $(seq 300); do curl -sf localhost:18081/health >/dev/null && break; sleep 1; done
  nix develop path:. -c python3 tools/server/serve_test_qwen4.py --url http://127.0.0.1:18081 > "$out/serve_test.txt" 2>&1 || true
  nix develop path:. -c python3 tools/bench/qwen4_image_req.py --url http://127.0.0.1:18081 > "$out/image.txt" 2>&1 || true
  nix develop path:. -c python3 tools/bench/qwen4_decode.py --url http://127.0.0.1:18081 --doc ~/eklow-bench/data/doc-32768.txt --kb 40 --n 3 > "$out/decode.txt" 2>&1 || true
' _ "$out" "$@"
grep -E "eklow-server:.*MB free|engine memory|a new low|placement:" "$out/serve.log" > "$out/memory.txt" || true
