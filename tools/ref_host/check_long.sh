#!/usr/bin/env bash
# The host reference's first 4 layers on the long prompt (12k tokens) against Q0: the first QSA layer (3) sees 2,997 pooled
# blocks and picks 512, so this is where the indexer's selection (not just the all-visible case of short and tools) is checked.
# Q0's long run is --fast (flash attention, f16 K/V, and llama.cpp's matmuls offloaded to the card even with --ngl 0, so
# there is no CPU band for it). Run under `nix develop`; about 4 minutes a run on 8 threads at nice 19.
#
#   QWEN4_GGUF=FIRST_SHARD tools/ref_host/check_long.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data=$HOME/Software/eklow-data/qwen4
q0=$data/q0 host=$data/host
gguf=${QWEN4_GGUF:?set QWEN4_GGUF to the first shard of Qwen4-35B-A3B-UD-Q4_K_M, unsloth rev 85a51187}
export OMP_NUM_THREADS=8
tensors="hc_init,ple_embd,hc_combine-,l_last-,hc_mixed-,linear_attn_out-,attn_output-,indexer_top_k-,ffn_moe_topk-,ffn_moe_out-,ffn_out-"
for mode in "long-4" "long-4-emu --emulate-cpu-quant"; do
  set -- $mode; n=$1; shift
  [[ -f $host/$n/index.json ]] || nice -n 19 "$root/build/ref-host/eklow-ref-host" --model "$gguf" --out "$host/$n" \
    --tokens-json "$q0/fwd/long/tokens.json" --tensors "$tensors" --threads 8 --layers 4 "$@"
  echo "=== $n against CUDA (long, last 256 positions)"
  nice -n 19 python3 -I "$root/tools/ref/qwen4/compare.py" "$q0/fwd/long" "$host/$n" --all --layers 0,1,2,3 \
    --tensors hc_mixed,hc_combine,attn_output,linear_attn_out,ffn_moe_out,ffn_out,l_last
done
