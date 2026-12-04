#!/usr/bin/env bash
# Several cold prompts in one server session (production's arguments, as qwen4-server.sh), each a different slice of the document, then warm decode
# requests on the last one; page-in counts (pgpgin) and the cold set's residency (fincore of shard 1) around each, under the card's lock (10 minutes).
#   [ENV=VALUE ...] tools/bench/qwen4-cold.sh OUT [COLD=5] [extra eklow-server flags]
set -e
out=${1:?out dir}; cold=${2:-5}; shift 2 || shift $#
mkdir -p "$out"
N=/nix/store
flock "$HOME/eklow-perf/gpu.lock" timeout 900 bash -c '
  out=$1; cold=$2; shift 2
  nix develop path:. -c ./build/eklow-server --model ~/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b --host 127.0.0.1 --port 18081 --slots 2 \
    --kv-pool 300000 --expert-profile ~/qwen4/profile-real.json \
    --embed-model '$N'/rxga3ywxisxmvmblmaqd9i40cr472wfr-embeddinggemma-2-Q8_0.gguf --embed-port 18082 --embed-alias embeddinggemma-2 \
    --embed-mmproj '$N'/ns0n6xhg02xrc8q5dqv6ck25yavlvm4v-mmproj-embeddinggemma-2-Q8_0.gguf --image-tokens 280 \
    --rerank-model '$N'/17qpgics2af89fglcgm3pf23wyvfvkra-qwen3-reranker-0.6b-q8_0.gguf --rerank-port 18085 --rerank-alias qwen3-reranker-0.6b --rerank-max-tokens 4096 \
    --mtp --mtp-k 1 --mmproj ~/qwen4/gguf/mmproj-F16.gguf --image-max-tokens 1024 "$@" >"$out/serve.log" 2>&1 &
  srv=$!
  trap "kill $srv 2>/dev/null; wait $srv 2>/dev/null" EXIT
  for i in $(seq 300); do curl -sf localhost:18081/health >/dev/null && break; sleep 1; done
  G=~/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  snap() { echo "$1: pgpgin $(awk "/^pgpgin/{print \$2}" /proc/vmstat) KB; shard1 cached $(fincore -b -n -o RES $G | tr -d " ") of $(stat -c %s $G); $(grep -E "^(MemFree|Cached)" /proc/meminfo | tr -s " " | tr "\n" " ") server $(grep -E "^(Rss|Pss_Anon|Pss_File|Anonymous):" /proc/$(pgrep -x eklow-server | head -1)/smaps_rollup | tr -s " " | tr "\n" " ")" | tee -a "$out/mem.txt"; }
  snap "after start"
  for k in $(seq 0 $((cold-1))); do
    nix develop path:. -c python3 tools/bench/qwen4_decode.py --url http://127.0.0.1:18081 --doc ~/eklow-bench/data/doc-524288.txt --kb 48 --offset-kb $((k*60)) --n 1 --max-tokens 40 | tee -a "$out/decode.txt"
    snap "after cold prompt $k"
  done
  nix develop path:. -c python3 tools/bench/qwen4_decode.py --url http://127.0.0.1:18081 --doc ~/eklow-bench/data/doc-524288.txt --kb 48 --offset-kb $(((cold-1)*60)) --n ${NREQ:-6} | tee -a "$out/decode.txt"
  snap "end"
' _ "$out" "$cold" "$@"
grep -E "request chatcmpl" "$out/serve.log" > "$out/requests.txt" || true
