#!/usr/bin/env bash
# spec-accept-qwen4.sh LABEL DRAFT.gguf TYPE NMAX: tokens per verify of one Qwen 4 35B-A3B draft in the pinned
# llama.cpp's (59b71652) CUDA llama-server on the 4090, greedy then temperature 1 / top-p 0.95 / top-k 20, on GSM8K,
# HumanEval and MT-Bench (SETS, N requests each, CONC at a time, MAXTOK new tokens) and then on the house prompts
# (one slot of 40k). TYPE is draft-mtp or draft-dflash2, NMAX the drafted tokens a verify (DFlash 2's block is 8, so
# 7); DRAFT.gguf "none" serves the target alone, "self" uses the target file's own MTP layer (TYPE draft-mtp). HOUSE_ONLY=1: the house prompts only. Run from `nix-shell tools/bench/shell.nix` (for the datasets). The
# server holds the 4090 lock for its whole life; CPU work is nice 19 at 8 threads (the owner's desktop).
set -euo pipefail
LABEL=$1 D=$2 TYPE=$3 NMAX=$4
N=${N:-16} CONC=${CONC:-8} PORT=${PORT:-8091} MAXTOK=${MAXTOK:-1024} SETS=${SETS:-"gsm8k humaneval mt-bench"}
Q=$HOME/Software/eklow-data/qwen4; R=$Q/spec; mkdir -p "$R"
G=$HOME/Software/fiona-replay-test/4090/gguf/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
SRV=${SRV:-$HOME/Software/fiona-replay-test/4090/llama-cuda-qwen4/bin/llama-server}
HERE=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH=/run/opengl-driver/lib
phase() {   # phase NAME SLOTS CTX_PER_SLOT DATASETS...
    local name=$1 np=$2 ctx=$3; shift 3
    local args=(-m "$G" --host 127.0.0.1 --port "$PORT" -np "$np" -c $((np * ctx)) -fa on --fit on --fit-target ${FITT:-3500} --threads 8 --jinja)
    if [ "$D" = self ]; then args+=(--spec-type "$TYPE" --spec-draft-n-max "$NMAX")   # the target file's own MTP layer
    elif [ "$D" != none ]; then args+=(--spec-draft-model "$D" --spec-type "$TYPE" --spec-draft-n-max "$NMAX" --spec-draft-ngl 99); fi
    echo "${args[*]}" > "$R/$LABEL.$name.cmd"
    flock "$HOME/.local/state/4090.lock" nice -n 19 "$SRV" "${args[@]}" > "$R/$LABEL.$name.server.log" 2>&1 &
    local sp=$!
    until curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
        kill -0 $sp 2>/dev/null || { echo "server died"; tail -20 "$R/$LABEL.$name.server.log"; return 1; }
        sleep 3
    done
    for s in ${SAMPLINGS:-greedy temp}; do
        case $s in greedy) samp=(--temperature 0 --top-p 1.0 --top-k 0);; temp) samp=(--temperature 1.0 --top-p 0.95 --top-k 20);; esac
        for d in "$@"; do
            python3 "$HERE/spec_accept.py" --url "http://127.0.0.1:$PORT" --dataset "$d" --n "$N" "${samp[@]}" \
                --max-tokens "$MAXTOK" --concurrency "$np" --label "$LABEL/$s" --out "$R/$LABEL.jsonl" | tee -a "$R/$LABEL.summary"
        done
    done
    pkill -P $sp 2>/dev/null || true; kill $sp 2>/dev/null || true; wait $sp 2>/dev/null || true
}

[ "${HOUSE_ONLY:-0}" = 1 ] || phase bench "$CONC" 6144 $SETS
phase house 1 40960 house
