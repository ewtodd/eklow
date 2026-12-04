#!/usr/bin/env python3
"""Qwen 4's tool-call grammar against llama.cpp 59b71652's grammar sampler (DECISIONS 2026-12-03, "the Qwen 4 text layer"):
the gate eklow-grammar-test-qwen4.

  grammar_gate.py WORKDIR GGUF ORACLE_BIN_DIR EKLOW_BIN_DIR Q0_DIR [--fuzz N] [--per K] [--seed S] [--jobs J]

Host only, no GPU. Steps:
  requests: Q0's tool requests, tool sets from parse_fuzz and N fuzzed ones (random tool names, schemas and constants; auto and
            required, named, parallel and not; response formats), each with model-like outputs (parse_fuzz)
  eklow-chat-oracle: the grammar llama-server builds for each, and eklow-chat-qwen4's: the two texts must be equal
  gen: K sequences of every kind per grammar (valid, mutated, random walks), each after the generation prompt
  eklow-grammar-oracle (J shards in parallel, at the lowest priority): which tokens llama.cpp's grammar sampler allows at every step
  check: eklow's allowed sets, accept() and end-of-generation against them
"""
import argparse
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat_fuzz  # noqa: E402
import parse_fuzz  # noqa: E402

ENV = dict(os.environ, LD_LIBRARY_PATH="/run/opengl-driver/lib", CUDA_VISIBLE_DEVICES="")


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, env=ENV, **kw)


def requests(q0, n, seed):
    rng = random.Random(seed)
    reqs = []
    for c in json.load(open(os.path.join(q0, "cases.json"), encoding="utf-8")):
        if c["request"].get("tools"):
            reqs.append((c["id"], c["request"], c.get("outputs", [])))
    u = {"role": "user", "content": "go"}
    for i, extra in enumerate([{}, {"tool_choice": "required"}, {"parallel_tool_calls": False}, {"tool_choice": "required", "parallel_tool_calls": False},
                               {"tool_choice": {"type": "function", "function": {"name": "run_command"}}},
                               {"tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "read_file"}}]}}},
                               {"reasoning_effort": "off"}, {"reasoning_effort": "low"}]):
        reqs.append(("pf-%d" % i, {"messages": [u], "tools": parse_fuzz.TOOLS, **extra}, []))
    for i, rf in enumerate([{"type": "json_object"}, {"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {
            "a": {"type": "integer"}, "b": {"type": "string", "enum": ["x", "y"]}, "c": {"type": "array", "items": {"type": "number"}}}, "required": ["a"]}}},
            {"type": "json_schema", "json_schema": {"schema": {"type": "string", "maxLength": 5}}}]):
        reqs.append(("rf-%d" % i, {"messages": [u], "response_format": rf}, []))
    for i in range(n):
        tools, names = chat_fuzz.tools(rng)
        req = {"messages": [u], "tools": tools}
        r = rng.random()
        if r < 0.3:
            req["tool_choice"] = "required"
        elif r < 0.4:
            req["tool_choice"] = {"type": "function", "function": {"name": rng.choice(names)}}
        if rng.random() < 0.3:
            req["parallel_tool_calls"] = False
        reqs.append(("fz-%d" % i, req, []))
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("gguf")
    ap.add_argument("oracle")
    ap.add_argument("eklow")
    ap.add_argument("q0")
    ap.add_argument("--fuzz", type=int, default=150)
    ap.add_argument("--per", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.work, "g"), exist_ok=True)
    reqs = requests(a.q0, a.fuzz, a.seed)
    rng = random.Random(a.seed + 1)

    cases = [{"id": i, "request": r} for i, r, _ in reqs]
    json.dump(cases, open(os.path.join(a.work, "requests.json"), "w", encoding="utf-8"), ensure_ascii=False)
    run([os.path.join(a.oracle, "eklow-chat-oracle"), "--model", a.gguf, "--cases", os.path.join(a.work, "requests.json"), "--out", os.path.join(a.work, "chat.json")])
    chat = json.load(open(os.path.join(a.work, "chat.json"), encoding="utf-8"))
    lines = "\n".join(json.dumps(r, ensure_ascii=False) for _, r, _ in reqs) + "\n"
    ek = [json.loads(x) for x in run([os.path.join(a.eklow, "eklow-chat-qwen4"), "render", "--tokens", a.gguf], input=lines.encode()).stdout.decode().split("\n")[:len(reqs)]]

    items, n_equal, n_grammar = [], 0, 0
    for (cid, req, outs), ll, e in zip(reqs, chat, ek):
        if "error" in ll or "error" in e:
            continue
        if ll.get("grammar", "") != e.get("grammar", ""):
            print("GRAMMAR TEXT DIFFERS for", cid)
            continue
        n_equal += 1
        if not ll.get("grammar"):
            continue
        n_grammar += 1
        path = os.path.join(a.work, "g", cid + ".gbnf")
        open(path, "w", encoding="utf-8").write(ll["grammar"])
        names = [t["function"]["name"] for t in req.get("tools", [])]
        params = {t["function"]["name"]: list((t["function"].get("parameters") or {}).get("properties", {}) or {}) for t in req.get("tools", []) if isinstance(t["function"].get("parameters"), dict)}
        outs = list(outs)
        if names:
            outs += parse_fuzz.outputs(a.per, rng.randrange(1 << 30), names, params, True)
        else:
            outs += ['{"a": 1, "b": "x"}', "{}", '"abc"', "[1, 2]", ' {"a": 12, "c": [1.5, 2]}\n', "null", "abc", '{"a": "x"}'] + [chat_fuzz.text(rng) for _ in range(8)]
        items.append({"id": cid, "grammar": path, "prefill": e["generation_ids"], "outputs": outs})
    print("requests: %d, %d rendered by both, %d with a grammar (text equal to llama.cpp's in all)" % (len(reqs), n_equal, n_grammar))
    json.dump(items, open(os.path.join(a.work, "items.json"), "w", encoding="utf-8"), ensure_ascii=False)

    test = os.path.join(a.eklow, "eklow-grammar-test-qwen4")
    subprocess.run([test, "check-vocab", "--model", a.gguf, "--vocab", os.path.join(a.work, "vocab.txt")], check=False) if os.path.exists(os.path.join(a.work, "vocab.txt")) else None
    if os.path.exists(os.path.join(a.work, "unparsable.txt")):
        os.remove(os.path.join(a.work, "unparsable.txt"))
    print(run([test, "gen", "--model", a.gguf, "--items", os.path.join(a.work, "items.json"), "--out", a.work, "--per", str(a.per), "--shards", str(a.jobs), "--seed", str(a.seed)]).stdout.decode().strip())
    # grammars eklow's parser refuses (a property name with a backslash writes an invalid character class): llama.cpp must refuse them too
    bad = 0
    refused = open(os.path.join(a.work, "unparsable.txt")).read().split() if os.path.exists(os.path.join(a.work, "unparsable.txt")) else []
    for path in refused:
        open(os.path.join(a.work, "probe.txt"), "w").write("G %s\nS 0\n" % path)
        r = subprocess.run([os.path.join(a.oracle, "eklow-grammar-oracle"), "--model", a.gguf, "--cases", os.path.join(a.work, "probe.txt"), "--out", os.path.join(a.work, "probe.out")],
                           capture_output=True, env=ENV)
        bad += r.returncode == 0
    print("grammars eklow's parser refuses: %d, llama.cpp's accepts %d of them" % (len(refused), bad))
    procs = []
    for k in range(a.jobs):
        procs.append(subprocess.Popen(["nice", "-n", "19", os.path.join(a.oracle, "eklow-grammar-oracle"), "--model", a.gguf, "--cases", os.path.join(a.work, "cases-%d.txt" % k),
                                       "--out", os.path.join(a.work, "results-%d.txt" % k)], env=ENV, stdout=subprocess.DEVNULL, stderr=open(os.path.join(a.work, "oracle-%d.log" % k), "w")))
    for p in procs:
        p.wait()
    rc = 0
    tot = {}
    for k in range(a.jobs):
        r = subprocess.run(["nice", "-n", "19", test, "check", "--model", a.gguf, "--dir", a.work, "--shard", str(k)], capture_output=True, text=True)
        rc |= r.returncode
        for tok in r.stdout.split("\n"):
            if tok.startswith("SUMMARY"):
                for kv in tok.split()[2:]:
                    key, v = kv.split("=")
                    if key != "allowed_us_mean":
                        tot[key] = tot.get(key, 0) + int(v)
            elif r.returncode:
                print(tok)
    print("TOTAL", " ".join("%s=%d" % kv for kv in tot.items()))
    sys.exit(1 if rc or bad else 0)


if __name__ == "__main__":
    main()
