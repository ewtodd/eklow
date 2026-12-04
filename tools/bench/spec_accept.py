#!/usr/bin/env python3
"""spec_accept.py: tokens accepted per verify step of a llama-server with a draft (Qwen 4's MTP head or DFlash 2).

Datasets are built as z-lab's dflash/benchmark.py builds them (same formats, Random(42) shuffle, first N rows;
MT-Bench's first turn) and sent to /v1/chat/completions (the target's own template, thinking on). Dataset "house"
posts the rendered private conversations in ~/Software/eklow-data/qwen4/prompts (the single-moment files, not the
sessions), already in Qwen 4's template, to /completion: they are read here and never copied anywhere.
The server reports drafted and accepted tokens (timings.draft_n, draft_n_accepted); every verify yields its
accepted tokens plus one sampled token, so with n tokens generated and a accepted:
    steps = n - 1 - a   (the first token comes out of the prefill)
    AL = (n - 1) / steps   per request; the pooled AL sums n-1 and steps over the requests (the draft card's way).
Raw per-request fields go to the JSONL file.
"""
import argparse, glob, json, os, random, statistics, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HOUSE = os.path.expanduser("~/Software/eklow-data/qwen4/prompts")
DATASETS = {   # copied from z-lab/dflash @ 07ebd93d dflash/benchmark.py
    "gsm8k": (("openai/gsm8k", "main"), {"split": "test"},
              lambda x: "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.".format(**x)),
    "humaneval": (("openai/openai_humaneval",), {"split": "test"},
                  lambda x: "Write a solution to the following problem and make sure that it passes the tests:\n```python\n{prompt}\n```".format(**x)),
    "mt-bench": (("HuggingFaceH4/mt_bench_prompts",), {"split": "train"}, lambda x: x["prompt"][0]),
}


def load(name, n):
    if name == "house":
        fs = sorted(f for f in glob.glob(HOUSE + "/*.txt") if "/session-" not in f)
        return [open(f).read() for f in fs[:n]]
    from datasets import load_dataset
    args, kw, fmt = DATASETS[name]
    rows = [fmt(r) for r in load_dataset(*args, **kw)]
    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    return [rows[order[i]] for i in range(min(n, len(order)))]


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--dataset", required=True, choices=list(DATASETS) + ["house"])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = load(a.dataset, a.n)
    lock = threading.Lock()
    out = open(a.out, "a")

    def one(i):
        samp = {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": 0.0, "cache_prompt": False}
        if a.temperature == 0:
            samp["seed"] = 0
        t0 = time.time()
        if a.dataset == "house":
            r = post(a.url, "/completion", {"prompt": prompts[i], "n_predict": a.max_tokens, **samp})
            n, fin = r["timings"]["predicted_n"], r["stop_type"]
        else:
            r = post(a.url, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompts[i]}], "max_tokens": a.max_tokens, "stream": False,
                "chat_template_kwargs": {"enable_thinking": not a.no_thinking}, **samp})
            n = r["timings"].get("predicted_n", r["usage"]["completion_tokens"]); fin = r["choices"][0]["finish_reason"]
        t = r.get("timings", {})
        acc = t.get("draft_n_accepted", 0)
        steps = n - 1 - acc
        rec = {"label": a.label, "dataset": a.dataset, "i": i, "prompt_n": t.get("prompt_n"), "predicted_n": n,
               "draft_n": t.get("draft_n", 0), "draft_n_accepted": acc, "steps": steps,
               "acceptance": (n - 1) / steps if steps > 0 and "draft_n" in t else None,
               "predicted_per_second": t.get("predicted_per_second"), "finish": fin, "wall_s": time.time() - t0}
        with lock:
            out.write(json.dumps(rec) + "\n"); out.flush()
        return rec

    with ThreadPoolExecutor(a.concurrency) as ex:
        recs = list(ex.map(one, range(len(prompts))))
    acc = [r["acceptance"] for r in recs if r["acceptance"] is not None]
    tps = [r["predicted_per_second"] for r in recs if r["predicted_per_second"]]
    st = sum(r["steps"] for r in recs if r["acceptance"] is not None)
    tk = sum(r["predicted_n"] - 1 for r in recs if r["acceptance"] is not None)
    summ = {"label": a.label, "dataset": a.dataset, "requests": len(recs),
            "al_pooled": tk / st if st else None, "al_mean": statistics.mean(acc) if acc else None,
            "tokens": sum(r["predicted_n"] for r in recs), "steps": st,
            "drafted": sum(r["draft_n"] for r in recs), "accepted": sum(r["draft_n_accepted"] for r in recs),
            "truncated": sum(r["finish"] in ("length", "limit") for r in recs),
            "decode_tps_median": statistics.median(tps) if tps else None}
    print(json.dumps(summ))
    out.write(json.dumps({"summary": summ}) + "\n"); out.close()


if __name__ == "__main__":
    main()
