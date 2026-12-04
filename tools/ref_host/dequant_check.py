"""Set the host reference's dequantization against gguf-py (llama.cpp 186eab1) on random blocks of every type in the
Flash-Next file: Q2_0, Q3_K, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL, BF16, F16, F32.

Usage: python tools/ref_host/dequant_check.py [--blocks N] [--seed S]
       (run from the repository root; build/ref-host/eklow-ref-host-dequant-test must exist; gguf-py is read from
       the llama.cpp checkout below, numpy, pyyaml and tqdm are what it imports)

Random bytes fill every block, except that each fp16 scale is replaced by a random finite half so that no
element is NaN or inf. Both sides compute float32 elements from the same blocks; a type passes when every element is
equal, and the report says how many are not and by how much (numpy and C may round a product differently in the last bit).
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/e-play/Software/eklow-data/flash-next/llama-186eab1/gguf-py")
from gguf import GGMLQuantizationType as T  # noqa: E402
from gguf import quants  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "build/ref-host/eklow-ref-host-dequant-test"

# offsets of the fp16 fields in a block
HALVES = {
    T.Q2_0: [0], T.Q4_0: [0], T.Q5_0: [0], T.Q8_0: [0], T.IQ4_NL: [0], T.IQ4_XS: [0],
    T.Q3_K: [108], T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208],
}
TYPES = [T.Q2_0, T.Q3_K, T.Q4_0, T.Q4_K, T.Q5_0, T.Q5_K, T.Q6_K, T.Q8_0, T.IQ4_XS, T.IQ4_NL, T.BF16, T.F16, T.F32]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    bad = 0
    with tempfile.TemporaryDirectory(dir="/home/e-play/Software/eklow-data/flash-next/tiny") as tmp:
        for t in TYPES:
            block, size = quants.GGML_QUANT_SIZES[t]
            if t == T.F32:
                data = rng.standard_normal((a.blocks, 1)).astype(np.float32).view(np.uint8).reshape(a.blocks, 4)
            elif t == T.F16:
                data = rng.standard_normal((a.blocks, 1)).astype(np.float16).view(np.uint8).reshape(a.blocks, 2)
            elif t == T.BF16:
                data = (rng.standard_normal((a.blocks, 1)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(a.blocks, 2)
            else:
                data = rng.integers(0, 256, (a.blocks, size), dtype=np.uint8)
                for off in HALVES[t]:
                    h = (rng.uniform(0.001, 2.0, a.blocks) * rng.choice([-1, 1], a.blocks)).astype(np.float16)
                    data[:, off:off + 2] = h.view(np.uint8).reshape(a.blocks, 2)
            want = quants.dequantize(data, t).astype(np.float32)
            src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
            data.tofile(src)
            subprocess.run([EXE, "--blocks", str(int(t)), src, dst], check=True)
            got = np.fromfile(dst, dtype=np.float32).reshape(want.shape)
            ne = int((got != want).sum())
            rel = np.linalg.norm((got - want).astype(np.float64)) / max(np.linalg.norm(want.astype(np.float64)), 1e-30)
            print(f"{t.name:8s} {data.shape[0]} blocks, {want.size} elements: {ne} differ, max abs diff {np.abs(got - want).max():.3e}, rel L2 {rel:.3e}"
                  + ("" if ne == 0 else "   FAIL"))
            bad += ne != 0
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
