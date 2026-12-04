"""Check that eklow-ref-host chose the oracle's experts, in the oracle's order.

Usage: python tools/ref_host/check_topk.py ORACLE_DIR TEST_DIR [--layers N]

The oracle's dump skips integer tensors, so ffn_moe_topk-N is not in it. Its ffn_moe_weights-N, though, are
get_rows(probs, topk): exact float copies of ffn_moe_probs-N at the chosen ids, in the order of the ids. This
recovers the oracle's ids from those two (the probability is looked up in the token's row; a value that occurs twice
in a row is reported, not guessed) and compares them with TEST_DIR's ffn_moe_topk-N.f32 (ids written as floats).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(d, name):
    idx = json.load(open(Path(d) / "index.json"))
    t = [e for e in idx["tensors"] if e["name"] == name][-1]
    return np.fromfile(Path(d) / t["file"], dtype=np.float32), t["ne"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle")
    ap.add_argument("test")
    ap.add_argument("--layers", type=int, default=4)
    a = ap.parse_args()
    bad = 0
    for il in range(a.layers):
        probs, ne = load(a.oracle, f"ffn_moe_probs-{il}")
        n_expert, T = ne[0], ne[1]
        wts, wne = load(a.oracle, f"ffn_moe_weights-{il}")
        K = wne[1]
        probs = probs.reshape(T, n_expert)
        wts = wts.reshape(T, K)
        ref = np.zeros((T, K), dtype=np.int64)
        ambiguous = 0
        for t in range(T):
            for i in range(K):
                hits = np.nonzero(probs[t] == wts[t, i])[0]
                if len(hits) != 1:
                    ambiguous += 1
                ref[t, i] = hits[0]
        got, gne = load(a.test, f"ffn_moe_topk-{il}")
        got = got.reshape(T, K).astype(np.int64)
        same_ordered = int((got == ref).all(axis=1).sum())
        same_set = int((np.sort(got, axis=1) == np.sort(ref, axis=1)).all(axis=1).sum())
        print(f"layer {il}: {T} tokens, ids identical in order at {same_ordered}, as sets at {same_set}, ambiguous lookups {ambiguous}")
        if same_ordered != T or ambiguous:
            bad += 1
    print("ffn_moe_topk: " + ("IDENTICAL" if not bad else "DIFFERENT"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
