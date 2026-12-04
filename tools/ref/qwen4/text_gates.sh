#!/bin/sh
# Qwen 4 35B-A3B's text layer gates (DECISIONS 2026-12-03, "the Qwen 4 text layer"): the tokenizer, the chat template, the output parser and
# the tool-call grammar against llama.cpp 59b71652 (Q0's ground truth and fresh oracle runs) and Hugging Face. Prints each gate's counts;
# exits 1 if any differs.
#
#   text_gates.sh BUILD_DIR GGUF DATA_DIR
#
# BUILD_DIR holds eklow-tok, eklow-chat-qwen4, eklow-parse-qwen4, eklow-grammar-test-qwen4 (ninja -C build/dg2 eklow-tok eklow-chat-qwen4
# eklow-parse-qwen4 eklow-grammar-test-qwen4); DATA_DIR is ~/Software/eklow-data/qwen4: q0/ (cases.json, strings.json, chat.json, tokens.json),
# hf/tokenizer.json (tokenizer-compat's), text/gguf_template.jinja, build/oracle-qwen4/bin. Python is the devshell's (gguf, tokenizers,
# jinja2); the machine is someone's desktop: everything at the lowest priority. The pre-tokenizer check over every code point
# (CLASSES=1, 1.4 minutes), the larger parser and chat runs (FUZZ) and the grammar gate (GRAMMAR=1, minutes) are optional.
set -u
export CUDA_VISIBLE_DEVICES=  # the oracles need only the CPU: no CUDA context on the 4090
BUILD=${1:?BUILD_DIR} GGUF=${2:?GGUF} DATA=${3:?DATA_DIR}
HERE=$(dirname "$0")
PY=${PY:-python3}
ORACLE="$DATA/build/oracle-qwen4/bin"
WORK="$DATA/text/work"
FUZZ=${FUZZ:-1000}
mkdir -p "$WORK"
rc=0
nice -n 19 $PY -I "$HERE/tok_compare.py" "$BUILD/eklow-tok" "$GGUF" "$DATA/hf/tokenizer.json" "$DATA/q0" --repo . \
  --oracle "$ORACLE/eklow-chat-oracle" --work "$WORK" || rc=1
if [ "${CLASSES:-0}" = 1 ]; then
  nice -n 19 $PY -I "$HERE/classes_check.py" "$BUILD/eklow-tok" "$GGUF" "$DATA/hf/tokenizer.json" || rc=1
fi
nice -n 19 $PY -I "$HERE/chat_compare.py" "$BUILD/eklow-chat-qwen4" "$GGUF" "$DATA/q0" "$DATA/text/gguf_template.jinja" \
  --oracle "$ORACLE/eklow-chat-oracle" --fuzz 10000 --seed 7 --work "$WORK" || rc=1
nice -n 19 $PY -I "$HERE/parse_compare.py" "$BUILD/eklow-parse-qwen4" "$GGUF" "$DATA/q0" \
  --oracle "$ORACLE/eklow-chat-oracle" --fuzz "$FUZZ" --seed 11 --work "$WORK" || rc=1
if [ "${GRAMMAR:-0}" = 1 ]; then
  mkdir -p "$DATA/text/gate"
  "$ORACLE/eklow-grammar-oracle" --model "$GGUF" --dump-vocab "$DATA/text/gate/vocab.txt" > /dev/null 2>&1
  nice -n 19 $PY -I "$HERE/grammar_gate.py" "$DATA/text/gate" "$GGUF" "$ORACLE" "$BUILD" "$DATA/q0" --fuzz 150 --per 25 --seed 1 --jobs 4 || rc=1
fi
exit $rc
