"""Compare tensors that hold -inf (a mask or a masked score) where compare_dumps.py cannot: its ||t - r|| is NaN at
every position where both sides hold -inf, so indexer_score-N and indexer_sel-N always print nan.

Usage: python tools/ref_host/check_masked.py ORACLE_DIR TEST_DIR [NAME ...]    (default: indexer_score-3 indexer_sel-3)

A tensor passes when its -inf positions are the same set in both, and its finite entries agree within relative L2
1e-5 (the threshold of compare_dumps.py's acceptance). Nothing else is relaxed. For indexer_sel the finite entries
are all 0, so there it is a pure check of which cells each token reads.
"""

import json
import sys
from pathlib import Path

import numpy as np


def load(d, name):
    idx = json.load(open(Path(d) / "index.json"))
    t = [e for e in idx["tensors"] if e["name"] == name][-1]
    return np.fromfile(Path(d) / t["file"], dtype=np.float32).astype(np.float64), t["ne"]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref_dir, test_dir = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or ["indexer_score-3", "indexer_sel-3"]
    bad = 0
    for name in names:
        r, rne = load(ref_dir, name)
        x, xne = load(test_dir, name)
        if rne != xne:
            print(f"{name}: shape {rne} vs {xne}")
            bad += 1
            continue
        ri, xi = np.isneginf(r), np.isneginf(x)
        other = (~np.isfinite(r) & ~ri).sum() + (~np.isfinite(x) & ~xi).sum()
        same = (ri == xi).all()
        fin = ~ri & ~xi
        rel = np.linalg.norm(x[fin] - r[fin]) / max(np.linalg.norm(r[fin]), 1e-30)
        ok = same and other == 0 and rel <= 1e-5
        print(f"{name}: {r.size} entries, -inf {int(ri.sum())} vs {int(xi.sum())}, -inf positions {'identical' if same else 'DIFFERENT'}, "
              f"finite {int(fin.sum())}, rel L2 of the finite {rel:.3e}, max abs {np.abs(x[fin] - r[fin]).max() if fin.any() else 0:.3e}"
              f"{'' if ok else '   FAIL'}")
        bad += not ok
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
