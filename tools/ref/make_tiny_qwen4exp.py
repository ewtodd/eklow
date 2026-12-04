"""A tiny random qwen4exp GGUF, to check eklow's reference forward against llama.cpp without the 66 GB file.

Usage: python3 tools/ref/make_tiny_qwen4exp.py VOCAB_GGUF OUT_GGUF

The tokenizer and everything else that is not the model comes from VOCAB_GGUF (a vocab-only file), so token
ids mean what they mean in the real model. The model is 4 layers (0-2 Gated DeltaNet, 3 QSA full attention),
hidden 64, 4 heads / 2 kv heads of 16, 8 experts (2 used), hyper-connection count 4 low rank 16, PLE on
layer 1, the real file's tensor names and all weights F32. Weights are random with scales that keep the
activations finite.
"""

import argparse

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

ap = argparse.ArgumentParser()
ap.add_argument("vocab")
ap.add_argument("out")
a = ap.parse_args()

rng = np.random.default_rng(7)
E, NL, H, HKV, D = 64, 4, 4, 2, 16
NE, NU, FE, FS = 8, 2, 32, 32
K, HK, HV, S = 4, 2, 6, 16
INNER = S * HV  # 96, also ssm.inner_size
KD, VD, CONV = S * HK, S * HV, 2 * S * HK + S * HV  # 32, 96, 160
HC, HCLR = 4, 16  # hyper connection count, low rank
IDX_NH, IDX_D, IDX_TOPK = 2, 8, 16
PND, PGM, PH, PCK = 16, 3, 2, 4  # ple head dim, ngram size, heads per ngram, conv kernel
PLE_LAYERS = (1,)
PLE_HEAD_SIZES = [997, 1009, 1013, 991]  # 4 primes near 1000
PLE_ROWS = sum(PLE_HEAD_SIZES)  # head_offsets are the running sum, the table has their sum of rows

r = GGUFReader(a.vocab)
n_vocab = len(r.fields["tokenizer.ggml.tokens"].data)
w = GGUFWriter(a.out, "qwen4exp")
SKIP = ("tokenizer.ggml.normalizer.nfc", "tokenizer.ggml.add_eos_token")
for key, f in r.fields.items():
    if key.startswith("GGUF.") or key.startswith(("qwen35moe.", "qwen4exp.", "split.", "quantize.")) or key in ("general.architecture", "general.file_type", *SKIP):
        continue
    vt = f.types[0]
    if vt == GGUFValueType.ARRAY:
        w.add_array(key, f.contents())
    else:
        w.add_key_value(key, f.contents(), vt)
p = "qwen4exp."
for k, v in {
    "block_count": NL, "context_length": 4096, "embedding_length": E, "attention.head_count": H,
    "attention.head_count_kv": HKV, "attention.key_length": D, "attention.value_length": D,
    "rope.dimension_count": 8, "expert_count": NE, "expert_used_count": NU,
    "expert_feed_forward_length": FE, "expert_shared_feed_forward_length": FS,
    "ssm.conv_kernel": K, "ssm.state_size": S, "ssm.group_count": HK, "ssm.time_step_rank": HV,
    "ssm.inner_size": INNER, "full_attention_interval": 4,
    "hyper_connection.count": HC, "hyper_connection.low_rank": HCLR,
    "attention.indexer.head_count": IDX_NH, "attention.indexer.key_length": IDX_D, "attention.indexer.top_k": IDX_TOPK,
    "ple.ngram_size": PGM, "ple.heads_per_ngram": PH, "ple.conv_kernel": PCK,
    "ple.eos_token_id": 248044, "ple.image_token_id": 248056, "embedding_length_per_layer_input": PND,
}.items():
    w.add_uint32(p + k, v)
w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-6)
w.add_float32(p + "rope.freq_base", 1e7)
w.add_array(p + "rope.dimension_sections", [3, 3, 2, 0])
w.add_array(p + "attention.compress_ratios", [0, 0, 0, 4])
w.add_array(p + "ple.layers", [1])
w.add_key_value(p + "ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071], GGUFValueType.ARRAY, GGUFValueType.UINT64)
w.add_key_value(p + "ple.head_vocab_sizes", PLE_HEAD_SIZES, GGUFValueType.ARRAY, GGUFValueType.UINT64)
w.add_key_value(p + "ple.head_offsets", [sum(PLE_HEAD_SIZES[:i]) for i in range(len(PLE_HEAD_SIZES))], GGUFValueType.ARRAY, GGUFValueType.UINT64)


def mat(name, *shape, scale=0.05):
    w.add_tensor(name, rng.normal(0, scale, shape).astype(np.float32))


def vec(name, n, mean=1.0, scale=0.1):
    w.add_tensor(name, (mean + rng.normal(0, scale, n)).astype(np.float32))


mat("token_embd.weight", n_vocab, E, scale=0.3)
mat("output.weight", n_vocab, E, scale=0.1)
vec("output_hc_norm.weight", E * HC)
mat("output_hc_down.weight", HCLR, E * HC)
mat("output_hc_up.weight", E * HC, HCLR)
mat("per_layer_token_embd.weight", PLE_ROWS, PND, scale=0.3)
for l in range(NL):
    b = f"blk.{l}."
    vec(b + "hc_attn_norm.weight", E * HC)
    mat(b + "hc_attn_up.weight", E * HC, HCLR)
    mat(b + "hc_attn_down.weight", HCLR, E * HC)
    mat(b + "hc_attn_inject.weight", HC, E * HC)
    vec(b + "hc_ffn_norm.weight", E * HC)
    mat(b + "hc_ffn_up.weight", E * HC, HCLR)
    mat(b + "hc_ffn_down.weight", HCLR, E * HC)
    mat(b + "hc_ffn_inject.weight", HC, E * HC)
    if (l + 1) % 4:
        mat(b + "attn_qkv.weight", CONV, E)
        mat(b + "attn_gate.weight", VD, E)
        mat(b + "ssm_conv1d.weight", CONV, K, scale=0.4)
        w.add_tensor(b + "ssm_dt.bias", rng.normal(0.5, 0.3, HV).astype(np.float32))
        w.add_tensor(b + "ssm_a", (-np.exp(rng.uniform(0, 1.5, HV))).astype(np.float32))
        mat(b + "ssm_beta.weight", HV, E)
        mat(b + "ssm_alpha.weight", HV, E)
        vec(b + "ssm_norm.weight", S)
        mat(b + "ssm_out.weight", E, VD)
    else:
        mat(b + "attn_q.weight", 2 * D * H, E)
        mat(b + "attn_k.weight", D * HKV, E)
        mat(b + "attn_v.weight", D * HKV, E)
        mat(b + "attn_output.weight", E, D * H)
        vec(b + "attn_q_norm.weight", D)
        vec(b + "attn_k_norm.weight", D)
        mat(b + "indexer.q_proj.weight", IDX_NH * IDX_D, E)
        mat(b + "indexer.k_proj.weight", IDX_D, E)
        vec(b + "indexer.q_norm.weight", IDX_D)
        vec(b + "indexer.k_norm.weight", IDX_D)
    if l in PLE_LAYERS:
        mat(b + "ple_key.weight", E * HC, E)
        mat(b + "ple_value.weight", E, E)
        vec(b + "ple_norm_key.weight", E * HC)
        vec(b + "ple_norm_query.weight", E * HC)
        vec(b + "ple_norm_conv.weight", E * HC)
        mat(b + "ple_conv1d.weight", E * HC, PCK, scale=0.4)
    mat(b + "ffn_gate_inp.weight", NE, E, scale=0.3)
    mat(b + "ffn_gate_exps.weight", NE, FE, E)
    mat(b + "ffn_up_exps.weight", NE, FE, E)
    mat(b + "ffn_down_exps.weight", NE, E, FE)
    w.add_tensor(b + "ffn_gate_inp_shexp.weight", rng.normal(0, 0.1, E).astype(np.float32))
    mat(b + "ffn_gate_shexp.weight", FS, E)
    mat(b + "ffn_up_shexp.weight", FS, E)
    mat(b + "ffn_down_shexp.weight", E, FS)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", a.out, "vocab", n_vocab)
