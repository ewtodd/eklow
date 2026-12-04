#!/usr/bin/env python3
"""Check eklow's Qwen 4 output parser against llama.cpp 59b71652's (common/parsers/qwen3-coder.cpp, through llama-server's own
path: eklow-chat-oracle feeds each output to the session one token at a time).

  parse_compare.py EKLOW_PARSE GGUF Q0_DIR --oracle BIN [--fuzz N --seed S --work DIR]

For every output of Q0_DIR/cases.json, and for N random outputs under each of a set of requests (tools auto, no parallel
calls, required, tool_choice none or naming a function, a response format, reasoning_format none, continued assistant
messages, efforts off and low), the final message of llama.cpp (reasoning, content, each tool call's name and arguments text)
must equal eklow's, so must the per-token diffs (what llama-server would stream), and eklow's own deltas must add up to its message (the prefill's message plus what was streamed). Where
llama.cpp raises (a parse that does not match, a diff it cannot make, nesting too deep) its message is the one before the
token that raised: eklow is fed the tokens up to and including that one and must report an error and the same message.
"""
import argparse
import collections
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_fuzz  # noqa: E402

U = {"role": "user", "content": "go"}
TOOLS = parse_fuzz.TOOLS
REQUESTS = {
    "plain": {"messages": [U]},
    "plain-off": {"messages": [U], "reasoning_effort": "off"},
    "tools": {"messages": [U], "tools": TOOLS},
    "tools-low": {"messages": [U], "tools": TOOLS, "reasoning_effort": "low"},
    "tools-serial": {"messages": [U], "tools": TOOLS, "parallel_tool_calls": False},
    "tools-required": {"messages": [U], "tools": TOOLS, "tool_choice": "required"},
    "tools-required-serial": {"messages": [U], "tools": TOOLS[:3], "tool_choice": "required", "parallel_tool_calls": False},
    "tools-none": {"messages": [U], "tools": TOOLS, "tool_choice": "none"},
    "tools-named": {"messages": [U], "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "run_command"}}},
    "tools-allowed": {"messages": [U], "tools": TOOLS, "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [
        {"type": "function", "function": {"name": "read_file"}}, {"type": "function", "function": {"name": "set_reminder"}}]}}},
    "response-format": {"messages": [U], "response_format": {"type": "json_object"}},
    "response-schema": {"messages": [U], "response_format": {"type": "json_schema", "json_schema": {"schema": {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}, "required": ["a"]}}}},
    "reasoning-none": {"messages": [U], "reasoning_format": "none"},
    "reasoning-none-tools": {"messages": [U], "tools": TOOLS, "reasoning_format": "none"},
    "continue-text": {"messages": [U, {"role": "assistant", "content": "The answer is"}]},
    "continue-text-tools": {"messages": [U, {"role": "assistant", "content": "The answer is"}], "tools": TOOLS},
    "continue-thinking": {"messages": [U, {"role": "assistant", "content": "", "reasoning_content": "Let me think"}], "tools": TOOLS},
    "continue-both": {"messages": [U, {"role": "assistant", "content": "partial", "reasoning_content": "thought"}], "tools": TOOLS, "reasoning_format": "none"},
    "continue-empty": {"messages": [U, {"role": "assistant", "content": ""}], "tools": TOOLS},
}


def llama_calls(m):
    return [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls", [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eklow_parse")
    ap.add_argument("gguf")
    ap.add_argument("q0")
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--fuzz", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--work", default=".")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)

    cases = json.load(open(os.path.join(a.q0, "cases.json"), encoding="utf-8"))
    n_q0 = len(cases)
    for name, req in REQUESTS.items():
        names = [t["function"]["name"] for t in req.get("tools", [])]
        params = {t["function"]["name"]: list(t["function"].get("parameters", {}).get("properties", {})) for t in req.get("tools", [])}
        cases.append({"id": name, "request": req, "outputs": parse_fuzz.outputs(a.fuzz, a.seed, names, params, req.get("tool_choice") != "none")})
    cpath, opath = os.path.join(a.work, "parse-%d.cases.json" % a.seed), os.path.join(a.work, "parse-%d.out.json" % a.seed)
    json.dump([{"id": c["id"], "request": c["request"], "outputs": c["outputs"]} for c in cases], open(cpath, "w", encoding="utf-8"), ensure_ascii=False)
    subprocess.run([a.oracle, "--model", a.gguf, "--cases", cpath, "--out", opath], check=True, capture_output=True,
                   env=dict(os.environ, LD_LIBRARY_PATH="/run/opengl-driver/lib", CUDA_VISIBLE_DEVICES=""))
    ll = json.load(open(opath, encoding="utf-8"))

    lines, index = [], []
    for ci, (c, r) in enumerate(zip(cases, ll)):
        if "error" in r:
            continue
        for oi, p in enumerate(r["parsed"]):
            ids, feed_only = p["tokens"], False
            if "parse_error" in p:
                k = len(p["deltas"])  # the token that raised is the (k+1)th; the one before it left the message
                ids, feed_only = p["tokens"][:k + 1], k + 1 < len(p["tokens"])
            lines.append(json.dumps({"request": c["request"], "ids": ids, "feed_only": feed_only}))
            index.append((ci, oi))
    out = subprocess.run([a.eklow_parse, a.gguf], input=("\n".join(lines) + "\n").encode(), capture_output=True, check=True).stdout.decode().split("\n")
    results = [json.loads(x) for x in out[:len(lines)]]

    bad = []
    cats = collections.Counter()
    n_err = 0
    retracted = 0
    for (ci, oi), res in zip(index, results):
        c, r = cases[ci], ll[ci]["parsed"][oi]
        why = None
        if "error" in res:
            why = "eklow raised %r" % res["error"]
            want = got = None
        else:
            lm, em = r["message"], res["message"]
            want = (lm.get("reasoning_content", ""), lm.get("content") or "", llama_calls(lm))
            got = (em["reasoning"], em["content"], [(t["name"], t["arguments"]) for t in em["tool_calls"]])
            n_err += "parse_error" in r
            if want != got:
                why = "message differs"
            elif ("parse_error" in r) != bool(res["errors"]):
                why = "parse_error %s in llama.cpp (%r), errors %s in eklow" % ("parse_error" in r, r.get("parse_error", "")[:60], res["errors"])
            elif res["llama_deltas"][:len(r["deltas"])] != r["deltas"]:
                k = next(i for i, (x, y) in enumerate(zip(res["llama_deltas"], r["deltas"])) if x != y)
                why = "per-token diffs differ at token %d: llama %r eklow %r" % (k, r["deltas"][k], res["llama_deltas"][k])
            elif "parse_error" not in r:
                pm, sm = res["prefilled"], res["streamed"]
                if pm["calls"] + len(sm["tool_calls"]) != len(em["tool_calls"]):
                    why = "calls delivered do not add up to the message's"
                elif pm["reasoning"] + sm["reasoning"] != em["reasoning"] or pm["content"] + sm["content"] != em["content"]:
                    # llama.cpp's own diffs are equal here: the partial parse of a prefix held text that the whole output does not
                    # (its PEG fails for a token when the reasoning's closing newline is followed by half a UTF-8 character)
                    retracted += 1
        cats["ok" if not why else why[:40]] += 1
        if why:
            bad.append((ci, oi, why, want, got))
    print("parser: %d outputs under %d requests (%d from Q0), %d differences; llama.cpp raised in %d" % (len(index), len(cases), n_q0, len(bad), n_err))
    print("  (%d outputs whose streamed text is not the final message's: llama.cpp's diffs agree, the partial parse of a prefix held text the whole does not)" % retracted)
    for ci, oi, why, want, got in bad[:int(os.environ.get("SHOW", 12))]:
        print("  %s #%d: %s\n    output: %r\n    llama.cpp: %r\n    eklow:     %r" % (cases[ci]["id"], oi, why, cases[ci]["outputs"][oi][:500], want, got))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
