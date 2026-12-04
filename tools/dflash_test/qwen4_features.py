# qwen4_features.py ORACLE_FWD_DIR OUT_DIR LAYERS: the draft's input features from llama.cpp's dump (the q0 ground truth,
# eklow-oracle's l_last-N: [rows][4 streams][2048], the residual after layer N's FFN, the layer's output; hc_combine-N is the mid-layer one, after the attention) as the draft takes them: the mean of
# the four streams (llama.cpp's DFlash capture, qwen4exp.cpp hc_stream_mean, over the layer's output), written as
# l_out-N.f32 [rows][2048], with tokens.txt, the ids of the dumped rows. Layers are comma-separated, e.g. 19,23,27,31,35.
import json, sys
import numpy as np

src, out, layers = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
idx = json.load(open(f"{src}/index.json"))
first, rows = idx["first_position"], idx["logits_rows"]
ids = json.load(open(f"{src}/tokens.json"))["ids"]
assert len(ids) == idx["n_tokens"]
import os
os.makedirs(out, exist_ok=True)
for l in layers:
    a = np.fromfile(f"{src}/l_last-{l}.f32", dtype=np.float32).reshape(rows, 4, 2048)
    a.mean(axis=1).astype(np.float32).tofile(f"{out}/l_out-{l}.f32")
open(f"{out}/tokens.txt", "w").write(" ".join(str(t) for t in ids[first:first + rows]) + "\n")
print(f"{out}: {rows} rows from position {first}, layers {layers}")
