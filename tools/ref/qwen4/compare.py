#!/usr/bin/env python3
"""Qwen 4 35B-A3B: a dump (eklow-ref-host, later the engine, or llama.cpp's CPU run) against a Q0 oracle dump, layer by
layer in the order the forward runs them.

  compare.py REF_DIR TEST_DIR [--tensors l_last,hc_combine,...] [--all] [--layers 0,3,39] [--last N]

Both are eklow-oracle format dumps (index.json, NAME.f32 / NAME.i32, logits.f32). A Q0 dump of a long prompt holds only
the last chunk's positions, the test dump may hold all of them: a tensor whose shapes differ in one dimension, the test's
being the whole sequence, is cut to the reference's last positions along it.

For each layer and tensor kind: relative L2 error |t - r| / |r| (NAME#1 of the hc_* kinds is the FFN's second mix).
Router picks (ffn_moe_topk of the test, the first n_expert_used of the oracle's ffn_moe_argsort): the share of positions
whose set of 8 experts is the same. indexer_top_k: the mean share of a position's picked visible blocks (of the reference) that the test picked too.
Logits: top-1 agreement and KL(ref || test) over the positions both hold, mean, median and max. --all prints every layer;
otherwise a layer whose errors are all below 1.5x the previous printed row's is folded.
"""
import argparse
import json
from pathlib import Path

import numpy as np

KINDS = ["hc_mixed", "hc_mixed#1", "ple_conv_out", "hc_combine", "attn_output", "linear_attn_out", "ffn_moe_logits",
         "ffn_moe_out", "ffn_shexp_gated", "ffn_out", "l_last"]


def index(d):
    idx = json.load(open(Path(d) / "index.json"))
    return idx, {t["name"]: t for t in idx["tensors"]}


def load(d, t):
    dt = np.int32 if t["file"].endswith(".i32") else np.float32
    return np.fromfile(Path(d) / t["file"], dtype=dt)


def pair(rd, rt, td, tt, name):
    """(ref, test) as float64 arrays of equal shape, or None. The test's extra leading positions are cut."""
    if name not in rt or name not in tt:
        return None
    rne, tne = rt[name]["ne"], tt[name]["ne"]
    r, x = load(rd, rt[name]), load(td, tt[name])
    if rne == tne:
        return r.astype(np.float64), x.astype(np.float64)
    diff = [i for i in range(4) if rne[i] != tne[i]]
    if len(diff) == 1 and tne[diff[0]] > rne[diff[0]]:
        d = diff[0]
        x = x.reshape(tne[::-1])  # numpy axes: ne[3], ne[2], ne[1], ne[0]
        ax = 3 - d
        sl = [slice(None)] * 4
        sl[ax] = slice(tne[d] - rne[d], None)
        return r.astype(np.float64), x[tuple(sl)].reshape(-1).astype(np.float64)
    return None


def rel(r, x):
    return np.linalg.norm(x - r) / (np.linalg.norm(r) + 1e-30)


def picks(d, idx, il, n_used):
    if f"ffn_moe_topk-{il}" in idx:
        return load(d, idx[f"ffn_moe_topk-{il}"]).astype(np.int64).reshape(-1, n_used)
    if f"ffn_moe_argsort-{il}" in idx:
        t = idx[f"ffn_moe_argsort-{il}"]
        return load(d, t).reshape(-1, t["ne"][0])[:, :n_used]
    return None


def logp(l):
    l = l - l.max(axis=1, keepdims=True)
    return l - np.log(np.exp(l).sum(axis=1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--tensors", default=",".join(KINDS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--layers", default="")
    ap.add_argument("--last", type=int, default=0, help="compare the logits of only the last N positions")
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--kpool", type=int, default=4, help="cells a pooled block of the indexer covers")
    a = ap.parse_args()
    ri, rt = index(a.ref)
    ti, tt = index(a.test)
    kinds = a.tensors.split(",")
    layers = [int(s) for s in a.layers.split(",")] if a.layers else list(range(40))
    print(f"{'layer':>5s} " + " ".join(f"{k[:11]:>11s}" for k in kinds) + "   router  top_k")
    prev = None
    for il in layers:
        vals, row = [], []
        for k in kinds:
            base, _, occ = k.partition("#")
            name = f"{base}-{il}" + (f"#{occ}" if occ else "")
            p = pair(a.ref, rt, a.test, tt, name)
            if p is None:
                vals.append(None)
                row.append(f"{'-':>11s}")
            else:
                e = rel(*p)
                vals.append(e)
                row.append(f"{e:11.2e}")
        router = top = ""
        r, x = picks(a.ref, rt, il, a.experts), picks(a.test, tt, il, a.experts)
        if r is not None and x is not None:
            if len(x) > len(r):
                x = x[len(x) - len(r):]
            if len(r) == len(x):
                router = f"{np.mean([set(u) == set(v) for u, v in zip(r.tolist(), x.tolist())]):7.4f}"
        n = f"indexer_top_k-{il}"
        if n in rt and n in tt:
            # the picked pools a position can see (pool p is visible from position 4p + 3 on); the invisible picks that
            # fill a short selection are arbitrary and left out
            r, x = load(a.ref, rt[n]), load(a.test, tt[n])
            wr, wt = rt[n]["ne"][0], tt[n]["ne"][0]
            r, x = r.reshape(-1, wr).astype(np.int64), x.reshape(-1, wt).astype(np.int64)
            if len(x) >= len(r):
                x = x[len(x) - len(r):]
                pos0 = ti["n_tokens"] - len(r)
                kp = a.kpool
                share = []
                for i, (u, v) in enumerate(zip(r, x)):
                    nv = (pos0 + i + 1) // kp
                    su, sv = set(u[u < nv].tolist()), set(v[v < nv].tolist())
                    if su:  # positions that see no pooled block pick nothing
                        share.append(len(su & sv) / len(su))
                top = f"{np.mean(share):7.4f}"
        got = [v for v in vals if v is not None]
        if not got and not router and not top:
            continue
        if not a.all and prev is not None and got and all(v < 1.5 * prev for v in got):
            continue
        print(f"{il:5d} " + " ".join(row) + f"  {router:>7s} {top:>7s}")
        if got:
            prev = max(got)
    for n in ("ple_embd", "model.input_embed", "hc_init", "result_norm"):
        p = pair(a.ref, rt, a.test, tt, n)
        if p is not None:
            print(f"{n}: rel L2 {rel(*p):.2e}")
    if not (Path(a.test) / "logits.f32").exists():
        return  # a run stopped after a few layers has none
    V = ri["n_vocab"]
    rr, tr = ri.get("logits_rows", ri["n_tokens"]), ti.get("logits_rows", ti["n_tokens"])
    rl = np.fromfile(Path(a.ref) / "logits.f32", dtype=np.float32).reshape(rr, V)
    tl = np.fromfile(Path(a.test) / "logits.f32", dtype=np.float32).reshape(tr, V)
    k = min(rr, tr, a.last) if a.last else min(rr, tr)
    rp, tp = logp(rl[rr - k:].astype(np.float64)), logp(tl[tr - k:].astype(np.float64))
    kl = (np.exp(rp) * (rp - tp)).sum(axis=1)
    top1 = (rp.argmax(1) == tp.argmax(1)).sum()
    print(f"logits over the last {k} positions: top-1 {top1}/{k}, KL mean {kl.mean():.3e}, median {np.median(kl):.3e}, max {kl.max():.3e}")


if __name__ == "__main__":
    main()
