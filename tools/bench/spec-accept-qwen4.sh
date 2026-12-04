#!/usr/bin/env bash
# spec-accept-qwen4.sh LABEL DRAFT.gguf TYPE NMAX [datasets]: tokens per verify of one Qwen 4 35B-A3B draft in the
# pinned llama.cpp's (59b71652) CUDA llama-server on the 4090, greedy then temperature 1 / top-p 0.95 / top-k 20.
# TYPE is draft-mtp or draft-dflash2, NMAX the drafted tokens a verify (DFlash 2's block is 8, so 7); DRAFT.gguf
# "none" serves the target alone. Run from `nix-shell tools/bench/shell.nix` (for the datasets). The server holds
# the 4090 lock for its whole life; CPU work is nice 19 at 8 threads (the owner's desktop). One request at a time
# for house prompts (up to ~30k tokens), CONC at a time for the benchmarks.
set -euo pipefail
LABEL=$1 D=$2 TYPE=$3 NMAX=$4; DS=${5:-gsm8k humaneval mt-bench house}
N=${N:-16} CONC=${CONC:-4} PORT=${PORT:-8091} MAXTOK=${MAXTOK:-2048}
Q=$HOME/Software/eklow-data/qwen4; R=$Q/spec; mkdir -p "$R"
G=$HOME/Software/fiona-replay-test/4090/gguf/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
SRV=${SRV:-$HOME/Software/fiona-replay-test/4090/llama-cuda-qwen4/bin/llama-server}
HERE=$(cd "$(dirname "$0")" && pwd)
args=(-m "$G" --host 127.0.0.1 --port "$PORT" -np "$CONC" -c $((CONC * 40960)) -fa on --fit on --fit-target ${FITT:-3500} --threads 8 --jinja)
[ "$D" = none ] || args+=(--spec-draft-model "$D" --spec-type "$TYPE" --spec-draft-n-max "$NMAX" --spec-draft-ngl 99)
echo "${args[*]}" > "$R/$LABEL.cmd"
export LD_LIBRARY_PATH=/run/opengl-driver/lib
flock "$HOME/.local/state/4090.lock" nice -n 19 "$SRV" "${args[@]}" > "$R/$LABEL.server.log" 2>&1 &
SP=$!
trap 'pkill -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT   # flock forks the server
until curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    kill -0 $SP 2>/dev/null || { echo "server died"; tail -20 "$R/$LABEL.server.log"; exit 1; }
    sleep 3
done
for s in ${SAMPLINGS:-greedy temp}; do
    case $s in greedy) samp=(--temperature 0 --top-p 1.0 --top-k 0);; temp) samp=(--temperature 1.0 --top-p 0.95 --top-k 20);; esac
    for d in $DS; do
        c=$CONC; [ "$d" = house ] && c=1
        python3 "$HERE/spec_accept.py" --url "http://127.0.0.1:$PORT" --dataset "$d" --n "$N" "${samp[@]}" \
            --max-tokens "$MAXTOK" --concurrency "$c" --label "$LABEL/$s" --out "$R/$LABEL.jsonl" | tee -a "$R/$LABEL.summary"
    done
done
