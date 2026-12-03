#!/usr/bin/env python3
"""Swift Inkling 2 Mini (ukisai/Swift-Inkling-2-Mini) in production's GGUF layout: unsloth's Inkling-2-Mini-UD-Q4_K_M
with the tensors Swift changed taken from one of ukisai's own GGUFs.

Swift changes 97 of Inkling 2 Mini's 1,244 tensors (attention Q, K, V and output in every block, and the output head); its
experts, routers and vision tower are the base model's bytes. ukisai's GGUFs re-quantize the NVFP4 experts from BF16 into
types eklow's expert kernels do not take, but their Q8_0 dense tensors come from the same conversion as unsloth's (the
unchanged ones are byte-identical). So: unsloth's file, the changed tensors' bytes from ukisai's, nothing quantized here.

  swift_splice.py --gguf-py DIR BASE DONOR CHANGED OUT

DIR is llama.cpp's gguf-py; BASE unsloth's Inkling-2-Mini-UD-Q4_K_M.gguf; DONOR ukisai's Swift-Inkling-2-Mini-Q4_K_M.gguf;
CHANGED a JSON list of the GGUF names Swift changed (ukisai's changed_tensors.json). Before writing, every tensor stored
alike in BASE and DONOR (same type and shape) must be byte-identical unless it is in CHANGED, and every changed one must be
stored alike; tensors BASE keeps in BF16 and DONOR in F32 must hold the same values. After writing, OUT is read back and
every tensor compared with the file it came from. Exits 1 on any mismatch.
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gguf-py", required=True, type=Path)
ap.add_argument("base", type=Path)
ap.add_argument("donor", type=Path)
ap.add_argument("changed", type=Path)
ap.add_argument("out", type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.gguf_py))

import numpy as np  # noqa: E402
import gguf  # noqa: E402

T = gguf.GGMLQuantizationType


def raw(t):
    return np.ascontiguousarray(t.data).reshape(-1).view(np.uint8)


def same(x, y):
    return x.size == y.size and bool(np.array_equal(x, y))


base = gguf.GGUFReader(a.base)
donor = gguf.GGUFReader(a.donor)
changed = set(json.load(open(a.changed)))
bt = {t.name: t for t in base.tensors}
dt = {t.name: t for t in donor.tensors}

missing = sorted(changed - bt.keys()) + sorted(changed - dt.keys())
if missing:
    sys.exit(f"changed tensors missing from a file: {missing}")

# 1. what the two files hold alike must be the same bytes outside the changed set
bad = []
counts = {"identical": 0, "changed": 0, "bf16=f32": 0, "stored differently (not compared)": 0, "only in base": 0}
for name, t in bt.items():
    d = dt.get(name)
    if d is None:
        counts["only in base"] += 1
        if name in changed:
            bad.append(f"{name}: changed but not in the donor")
        continue
    alike = t.tensor_type == d.tensor_type and list(t.shape) == list(d.shape)
    if name in changed:
        if not alike:
            bad.append(f"{name}: changed but stored as {t.tensor_type.name} {list(t.shape)} vs {d.tensor_type.name} {list(d.shape)}")
        elif same(raw(t), raw(d)):
            print(f"note: {name} is in the changed list but its {t.tensor_type.name} bytes are the base's", flush=True)
        counts["changed"] += 1
    elif alike:
        if not same(raw(t), raw(d)):
            bad.append(f"{name}: differs but is not in the changed list")
        counts["identical"] += 1
    elif t.tensor_type == T.BF16 and d.tensor_type == T.F32 and list(t.shape) == list(d.shape):
        bits = (raw(t).view(np.uint16).astype(np.uint32) << 16)
        if not np.array_equal(bits, raw(d).view(np.uint32)):
            bad.append(f"{name}: BF16 values differ from the donor's F32")
        counts["bf16=f32"] += 1
    else:
        counts["stored differently (not compared)"] += 1
for k, v in counts.items():
    print(f"{k:36s} {v}")
if bad:
    print("\n".join(bad))
    sys.exit(1)

# 2. write: the base's metadata (named for Swift), its tensors in order, the changed ones' bytes from the donor
def field(reader, key):
    f = reader.get_field(key)
    return f.contents() if f else None


S = gguf.GGUFValueType.STRING
new = {
    "general.name": (S, "Swift Inkling 2 Mini"),
    "general.basename": (S, "Swift-Inkling-2-Mini"),
    "general.license": (S, "apache-2.0"),
    "general.base_model.count": (gguf.GGUFValueType.UINT32, 1),
    "general.base_model.0.name": (S, "Swift Inkling 2 Mini"),
    "general.base_model.0.organization": (S, "Ukisai"),
    "general.base_model.0.repo_url": (S, "https://huggingface.co/ukisai/Swift-Inkling-2-Mini"),
}
w = gguf.GGUFWriter(a.out, arch=field(base, "general.architecture"), endianess=base.endianess)
if (al := field(base, "general.alignment")) is not None:
    w.data_alignment = al
for f in base.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    sub = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    if f.name in new:
        vt, val = new.pop(f.name)
        w.add_key_value(f.name, val, vt)
    else:
        w.add_key_value(f.name, f.contents(), vt, sub_type=sub)
for k, (vt, val) in new.items():
    w.add_key_value(k, val, vt)
for t in base.tensors:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in base.tensors:
    src = dt[t.name] if t.name in changed else t
    w.write_tensor_data(src.data, tensor_endianess=base.endianess)
w.close()

# 3. read back
out = gguf.GGUFReader(a.out)
if [t.name for t in out.tensors] != [t.name for t in base.tensors]:
    sys.exit("written tensors differ in names or order")
bad = 0
for t in out.tensors:
    src = dt[t.name] if t.name in changed else bt[t.name]
    if t.tensor_type != src.tensor_type or list(t.shape) != list(src.shape) or not same(raw(t), raw(src)):
        print(f"read back: {t.name} differs from its source")
        bad += 1
print(f"read back: {len(out.tensors)} tensors, {len(changed)} from the donor, {bad} mismatches")
for k in ("general.name", "general.basename", "general.architecture"):
    print(f"{k} = {field(out, k)}")
sys.exit(1 if bad else 0)
