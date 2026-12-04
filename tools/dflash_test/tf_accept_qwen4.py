# tf_accept_qwen4.py: teacher-forced acceptance of RadixArk's Qwen 4 draft on the target's real hidden states (q0's dump of
# the last rows of a prompt: l_last-N [rows][4][2048] (the residual after layer N)), per way of taking the draft's features from the four hyper-connection
# streams (mean, one stream) and per block mask (causal or not inside the block). At each anchor p the draft's greedy path
# (model.py's CandidateSelector.select) is compared with the text that follows; the score is the mean accepted prefix + 1.
#   python3 -I tf_accept_qwen4.py DRAFT_HF_DIR TARGET_GGUF FWD_DIR OUT_JSON [STRIDE]
import importlib.util, json, sys
import numpy as np, torch, gguf
from safetensors.torch import load_file
from transformers import Qwen3Config

MODEL_PY = "/home/e-play/Software/eklow-data/dflash-src/dflash/model.py"
draft_dir, target_gguf, fwd, out = sys.argv[1:5]
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 4
torch.set_grad_enabled(False)
spec = importlib.util.spec_from_file_location("dflash_model", MODEL_PY)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = json.load(open(f"{draft_dir}/config.json"))
idx = json.load(open(f"{fwd}/index.json")); first, rows = idx["first_position"], idx["logits_rows"]
ids = json.load(open(f"{fwd}/tokens.json"))["ids"][first:first + rows]
r = gguf.GGUFReader(target_gguf); tens = {t.name: t for t in r.tensors}
emb_t, out_t = tens["token_embd.weight"], tens["output.weight"]
head_w = torch.from_numpy(gguf.quants.dequantize(np.asarray(out_t.data), out_t.tensor_type).astype(np.float32))
def emb_rows(rs):
    return torch.from_numpy(np.concatenate([gguf.quants.dequantize(np.asarray(emb_t.data[i:i + 1]), emb_t.tensor_type) for i in rs]).astype(np.float32))
head = torch.nn.Linear(2048, head_w.shape[0], bias=False); head.weight = torch.nn.Parameter(head_w, requires_grad=False)
sd = {(k + ".weight" if k.startswith("candidate_selector.") and k.endswith("codebook") else k): v.float() for k, v in load_file(f"{draft_dir}/model.safetensors").items()}
layers = cfg["dflash_config"]["target_layer_ids"]
hc = {l: np.fromfile(f"{fwd}/l_last-{l}.f32", dtype=np.float32).reshape(rows, 4, 2048) for l in layers}
mask_id = cfg["dflash_config"]["mask_token_id"]
B = 8
res = {}
for causal in (True, False):
    c = Qwen3Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "auto_map", "dtype")})
    c.dflash_config = cfg["dflash_config"]; c.num_target_layers = 40; c.is_causal = causal; c._attn_implementation = "sdpa"
    model = m.DFlash2DraftModel(c); model.load_state_dict(sd, strict=True); model = model.float().eval()
    for name, f in (("mean", lambda a: a.mean(1)), ("s0", lambda a: a[:, 0]), ("s1", lambda a: a[:, 1]), ("s2", lambda a: a[:, 2]), ("s3", lambda a: a[:, 3])):
        feats = np.concatenate([f(hc[l]) for l in layers], axis=1)
        tot = n = first_ok = 0
        for p in range(8, rows - B, stride):
            idl = [ids[p]] + [mask_id] * (B - 1)
            noise = emb_rows(idl)[None]
            th = torch.from_numpy(feats[:p])[None]
            hid = model(target_hidden=th, noise_embedding=noise, position_ids=torch.arange(p + B)[None])[:, 1 - B:, :]
            logits = head(hid)
            path, _, _ = model.candidate_selector.select(hid, logits, torch.tensor([ids[p]]), 0.0)
            truth = ids[p + 1:p + B]; k = 0
            for a, b in zip(path[0].tolist(), truth):
                if a != b: break
                k += 1
            tot += k + 1; n += 1; first_ok += k > 0
        res[f"causal={causal} {name}"] = {"anchors": n, "mean_len": tot / n, "first_ok": first_ok / n}
        print(f"causal={causal} {name}: {tot / n:.2f} tokens a block, first position right {first_ok / n:.2f} ({n} anchors)", flush=True)
json.dump(res, open(out, "w"), indent=1)
