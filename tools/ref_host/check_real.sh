#!/usr/bin/env bash
# The host reference on the real Qwen 4 35B-A3B against Q0 (llama.cpp 59b71652, CUDA) and the CPU backend's band.
#
#   QWEN4_GGUF=FIRST_SHARD tools/ref_host/check_real.sh NAME...   (short, tools; run under `nix develop`, nice 19, 8 threads)
#
# For each prompt, with Q0 in ~/Software/eklow-data/qwen4/q0 (fwd/NAME = CUDA, cpu/NAME = llama.cpp's CPU backend, made
# by q0.sh with Q0_NGL=0 Q0_FWD=cpu Q0_GEN=0) and the host's dumps in ~/Software/eklow-data/qwen4/host:
#   NAME        the exact fp32 forward, free-running
#   NAME-emu    the same with --emulate-cpu-quant (llama.cpp's CPU activation quantization)
#   NAME-tf     the exact forward started from CUDA's residual at every layer (short only: it needs every position)
#   NAME-tf-emu the emulated forward started from the CPU backend's residual at every layer (short only)
# and prints compare.py of each against its oracle, plus CUDA against the CPU backend (the band).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data=$HOME/Software/eklow-data/qwen4
q0=$data/q0 host=$data/host
gguf=${QWEN4_GGUF:?set QWEN4_GGUF to the first shard of Qwen4-35B-A3B-UD-Q4_K_M, unsloth rev 85a51187}
export OMP_NUM_THREADS=8
tensors="model.input_embed,hc_init,ple_embd,ple_gate-,ple_gated_value-,ple_conv_out-,hc_combine-,l_last-,hc_mixed-,hc_gate-,hc_inject-"
tensors+=",linear_attn_out-,attn_output-,indexer_top_k-,ffn_moe_topk-,ffn_moe_weights_norm-,ffn_moe_logits-,ffn_moe_out-"
tensors+=",ffn_shexp_gated-,ffn_out-,result_norm,result_output"
run() {  # out_name extra flags...
  local n=$1 name=$2; shift 2
  [[ -f $host/$n/logits.f32 ]] && return 0
  nice -n 19 "$root/build/ref-host/eklow-ref-host" --model "$gguf" --out "$host/$n" --tokens-json "$q0/fwd/$name/tokens.json" \
    --tensors "$tensors" --threads 8 "$@" 2>&1 | tail -1
}
cmp() { nice -n 19 nix develop "path:$root" -c python3 -I "$root/tools/ref/qwen4/compare.py" "$@"; }
for name in "$@"; do
  echo "##### $name"
  run "$name" "$name"
  run "$name-emu" "$name" --emulate-cpu-quant
  if [[ $name == short ]]; then
    run "$name-tf" "$name" --teacher "$q0/fwd/$name"
    run "$name-tf-emu" "$name" --emulate-cpu-quant --teacher "$q0/cpu/$name"
  fi
  echo "=== CPU backend (test) against CUDA (ref): the band"
  cmp "$q0/fwd/$name" "$q0/cpu/$name" --last 512
  echo "=== host exact against CUDA"
  cmp "$q0/fwd/$name" "$host/$name" --last 512
  echo "=== host exact against the CPU backend"
  cmp "$q0/cpu/$name" "$host/$name" --last 512
  echo "=== host emulating the CPU backend's quantization against the CPU backend"
  cmp "$q0/cpu/$name" "$host/$name-emu" --last 512
  if [[ $name == short ]]; then
    echo "=== layer by layer: host exact, started from CUDA's residual, against CUDA"
    cmp "$q0/fwd/$name" "$host/$name-tf" --last 512
    echo "=== layer by layer: host emulating, started from the CPU backend's residual, against the CPU backend"
    cmp "$q0/cpu/$name" "$host/$name-tf-emu" --last 512
  fi
done
