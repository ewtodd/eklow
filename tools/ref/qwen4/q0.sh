#!/usr/bin/env bash
# Qwen 4 35B-A3B's Q0 ground truth from llama.cpp 59b71652 (qwen4exp, CUDA) on the 4090 (DECISIONS 2026-12-03).
#   q0.sh OUT_DIR GGUF ORACLE_BIN_DIR [NAMES]   (NAMES: the forward prompts to run, default all four)
# OUT_DIR must already hold q0.py's cases.json, strings.json and prompts/ (q0.py cases, q0.py prompts). Writes:
#   chat.json      the template, generation prompt, grammar and parsed outputs of every case (eklow-chat-oracle)
#   tokens.json    llama.cpp's tokens of every string (plain and with special tokens parsed)
#   fwd/NAME/      for each forward prompt: tokens.json, index.json, the dumped tensors, logits.f32 (the dumped
#                  positions), gen.json and logits_gen.f32 (a greedy continuation), gen.NAME.i32 (each decode step's
#                  indexer picks and router picks)
# short and tools run in reference mode (fp32 K/V, no flash attention), every layer on the card (--ngl 99; the
# n-gram table's rows are looked up on the CPU); long and deep run --fast (flash attention, f16 K/V, as llama-server
# runs; with Q0_NGL=0 Q0_FWD=cpu the same dumps from the CPU backend, into cpu/: for short and tools only, since --fast turns
# llama.cpp's op offload on and a "CPU" run of long or deep would still multiply on the card), the only way the 12k and 33k prompts fit beside the weights. Names a graph gives twice (the hc_* tensors, once
# for attention and once for the FFN) are NAME and NAME#1; hc_combine-L is the residual after attention, l_last-L after the FFN. Holds ~/.local/state/4090.lock for the forward passes.
set -euo pipefail
out=$1 gguf=$2 bin=$3 names=${4:-short tools long deep}
# Q0_GEN=N overrides the number of greedy tokens (0 for the CPU band)
ngl=${Q0_NGL:-99} fwd=${Q0_FWD:-fwd} threads=${Q0_THREADS:-8}  # Q0_NGL=0 Q0_FWD=cpu: llama.cpp's CPU backend, the band of CPU against CUDA
export LD_LIBRARY_PATH=/run/opengl-driver/lib
cd "$out"
[[ -s chat.json ]] || "$bin/eklow-chat-oracle" --model "$gguf" --cases cases.json --out chat.json
[[ -s tokens.json ]] || "$bin/eklow-chat-oracle" --model "$gguf" --tokenize strings.json --out tokens.json

# every layer: the residual streams (hc_combine: after attention; hc_combine#1: after the FFN = l_last), the hyper-
# connection mixes, the DeltaNet/QSA outputs, the router's picks and weights, the MoE and shared-expert outputs, the
# n-gram (PLE) tensors of its layer, the indexer's picks, and the head (result_norm, hc_mixed and hc_gate without a layer)
every="model.input_embed,hc_init,ple_embd,ple_gate-,ple_gated_value-,ple_conv_out-,hc_combine-,l_last-,hc_mixed-,hc_gate-,hc_inject-"
every+=",linear_attn_out-,attn_output-,indexer_top_k-,ffn_moe_argsort-,ffn_moe_weights_norm-,ffn_moe_logits-"
every+=",ffn_moe_out-,ffn_shexp_gated-,ffn_out-,hc_mixed\$,hc_gate\$,result_norm,result_output"
# the inner tensors of a few layers (DeltaNet 0 1 2 36 37 38, QSA 3 19 39, and the layers around the first QSA)
inner="linear_attn_qkvz Qcur Kcur Vcur indexer_k_raw indexer_pool_k_new indexer_k indexer_q indexer_score attn_pregate"
inner+=" gate_sigmoid z beta alpha a_softplus gate conv_output_silu q_conv_predelta k_conv_predelta v_conv_predelta"
inner+=" final_output state_predelta"
detail_slots="0 1 2 3 4 19 36 37 38 39"
detail=""
for s in $detail_slots; do for t in $inner; do detail+=",$t-$s\$"; done; done
# the short prompt's every layer, plus the attention's selection mask and probabilities
short_extra=",indexer_sel-,kq_soft_max-,indexer_score-,indexer_k-,indexer_q-,Qcur-,Kcur-,Vcur-,gate_sigmoid-,attn_pregate-,final_output-,z-,beta-,alpha-,conv_output_silu-"
gen="indexer_top_k-,ffn_moe_argsort-"

mkdir -p "$HOME/.local/state"
exec 9>"$HOME/.local/state/4090.lock"
flock 9
run() {  # name ubatch dump_last generate tensors extra_flags
  [[ " $names " == *" $1 "* ]] || return 0
  mkdir -p "$fwd/$1"
  nice -n 19 "$bin/eklow-oracle" --model "$gguf" --out "$fwd/$1" --prompt-file "prompts/$1.txt" --ngl "$ngl" --threads "$threads" \
    --ubatch "$2" --dump-last "$3" --generate "${Q0_GEN:-$4}" --tensors "$5" --gen-tensors "$gen" $6 2>"$fwd/$1/oracle.log"
  tail -2 "$fwd/$1/oracle.log"
}
run short 0 0 64 "$every$short_extra" ""
run tools 512 512 64 "$every$detail" ""
run long 512 256 32 "$every$detail" --fast
run deep 512 128 32 "$every" --fast
du -sh "$fwd"/*
