#!/usr/bin/env python3
"""Tests of eklow-server serving Qwen 4 35B-A3B through its HTTP API (stdlib only). Start the server first, then:

  serve_test_qwen4.py --url http://127.0.0.1:18081 [--tools-rounds N] [--snap-out F | --snap-cold F]

Checks (each prints ok / FAIL, exit 1 if any failed): /health, /v1/models, /metrics; a whole and a streamed chat with
reasoning_content apart from content and usage; the reasoning efforts (xhigh, high, low, off accepted; minimal, medium, max
and others a 400), enable_thinking, chat_template_kwargs; a tool call whole and streamed, tool_choice required and none,
the call's arguments typed as the schema says; a turn after the tool's result served from the slot (cached tokens); stop
strings; a seed's repeat; two requests at once; a cancelled request that leaves the server answering; a shared 4k+ system prompt reused by a request with another last message (cached tokens; --snap-cold compares its answer with a cold server's); prefill-only; and the
end of a turn under the tool grammar, repeated (tools on, an answer that needs no call, seeds 1..N: no failed request).
"""
import argparse
import concurrent.futures
import http.client
import json
import sys
import threading
import time
import urllib.parse


def post(url, body, stream=False, timeout=3600, path="/v1/chat/completions"):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    c.request("POST", path, json.dumps(dict(body, stream=stream)), {"content-type": "application/json"})
    r = c.getresponse()
    if not stream:
        data = r.read()
        c.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data
    return r.status, (c, r)


def get(url, path):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    c.request("GET", path)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def chat(url, messages, **kw):
    status, j = post(url, dict(messages=messages, **kw))
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {j}")
    return j


def stream_chat(url, messages, **kw):
    """Streamed request; returns (reasoning, content, tool_calls, finish_reason, usage, chunks)."""
    status, (c, r) = post(url, dict(messages=messages, stream_options={"include_usage": True}, **kw), stream=True)
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {r.read()[:300]!r}")
    reasoning = content = ""
    calls, finish, usage, chunks = {}, None, None, 0
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ev = json.loads(line[5:])
        chunks += 1
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                calls[tc.get("index", len(calls))] = tc
            finish = ch.get("finish_reason") or finish
    c.close()
    return reasoning, content, [calls[k] for k in sorted(calls)], finish, usage, chunks


FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else (f"  {detail}" if detail else "")), flush=True)
    if not ok:
        FAILED.append(name)


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "string", "enum": ["metric", "imperial"]}},
    "required": ["city"]}}}
TIME = {"type": "function", "function": {"name": "get_time", "description": "Current time in a time zone", "parameters": {
    "type": "object", "properties": {"zone": {"type": "string"}}, "required": ["zone"]}}}


def run(a):
    url = a.url
    st, body = get(url, "/health")
    check("health", st == 200 and b"ok" in body)
    st, body = get(url, "/v1/models")
    mj = json.loads(body)
    check("models", st == 200 and mj["data"][0]["meta"]["n_slots"] == 2, str(mj["data"][0]["meta"]))
    st, body = get(url, "/metrics")
    check("metrics", st == 200 and b"eklow" in body or b"kv" in body, body[:80].decode())

    msgs = [{"role": "user", "content": "In one sentence, why is the sky blue?"}]
    j = chat(url, msgs, max_tokens=1200, temperature=0, seed=1)
    m = j["choices"][0]["message"]
    check("whole: reasoning apart from content", bool(m.get("reasoning_content")) and bool(m.get("content")) and "</think>" not in m["content"],
          f"reasoning {len(m.get('reasoning_content') or '')} chars, content {m.get('content')!r}")
    u = j["usage"]
    check("whole: usage", u["prompt_tokens"] > 10 and u["completion_tokens"] > 5 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], str(u))
    r, c, calls, fin, usage, chunks = stream_chat(url, msgs, max_tokens=1200, temperature=0, seed=1)
    check("stream: pieces, finish, usage", chunks > 10 and fin == "stop" and usage and usage["completion_tokens"] > 5, f"chunks {chunks} finish {fin} usage {usage}")
    check("stream equals whole at temperature 0", (r, c) == (m["reasoning_content"], m["content"]) or (r.strip(), c.strip()) == (m["reasoning_content"].strip(), m["content"].strip()),
          f"whole {m['content']!r} stream {c!r}")

    # efforts
    for eff in ("xhigh", "high", "low", "off"):
        j = chat(url, msgs, max_tokens=1200, reasoning_effort=eff, temperature=0)
        mm = j["choices"][0]["message"]
        if eff == "off":
            check("effort off: no reasoning", not mm.get("reasoning_content") and bool(mm.get("content")), repr(mm)[:200])
        else:
            check(f"effort {eff}", bool(mm.get("reasoning_content")) and bool(mm.get("content")), f"{j['usage']['completion_tokens']} tokens")
    for eff in ("minimal", "medium", "max", "bogus"):
        st, body = post(url, dict(messages=msgs, max_tokens=8, reasoning_effort=eff))
        check(f"effort {eff}: 400", st == 400, f"{st} {str(body)[:200]}")
    j = chat(url, msgs, max_tokens=1200, chat_template_kwargs={"enable_thinking": False}, temperature=0)
    check("enable_thinking false: no reasoning", not j["choices"][0]["message"].get("reasoning_content"))
    j = chat(url, msgs, max_tokens=1200, chat_template_kwargs={"reasoning_effort": "low"}, temperature=0)
    check("chat_template_kwargs reasoning_effort", bool(j["choices"][0]["message"].get("reasoning_content")))
    st, body = post(url, dict(messages=msgs, max_tokens=8, chat_template_kwargs={"enable_thinking": False}, reasoning_effort="high"))
    check("conflicting thinking settings: 400", st == 400, f"{st} {str(body)[:200]}")

    # tools
    tmsgs = [{"role": "user", "content": "What is the weather in Lisbon for 3 days, in metric units? Use the tool."}]
    j = chat(url, tmsgs, tools=[WEATHER, TIME], max_tokens=1500, temperature=0)
    ch = j["choices"][0]
    tc = ch["message"].get("tool_calls") or []
    args = json.loads(tc[0]["function"]["arguments"]) if tc else {}
    check("tool call whole", ch["finish_reason"] == "tool_calls" and tc and tc[0]["function"]["name"] == "get_weather" and args.get("city") == "Lisbon",
          f"{ch['finish_reason']} {tc}")
    check("tool call arguments typed", isinstance(args.get("days"), int) and args.get("units") == "metric", str(args))
    r, c, calls, fin, usage, chunks = stream_chat(url, tmsgs, tools=[WEATHER, TIME], max_tokens=1500, temperature=0)
    sargs = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    check("tool call streamed", fin == "tool_calls" and calls and calls[0]["function"]["name"] == "get_weather" and sargs.get("city") == "Lisbon",
          f"{fin} {calls}")
    j = chat(url, tmsgs, tools=[WEATHER, TIME], tool_choice="required", max_tokens=1500, temperature=0, reasoning_effort="off")
    check("tool_choice required (effort off)", j["choices"][0]["finish_reason"] == "tool_calls", str(j["choices"][0])[:300])
    j = chat(url, tmsgs, tools=[WEATHER, TIME], tool_choice="none", max_tokens=1500, temperature=0)
    check("tool_choice none: no call", not j["choices"][0]["message"].get("tool_calls") and j["choices"][0]["finish_reason"] == "stop")
    # the turn after the tool's result, from the slot
    first = chat(url, tmsgs, tools=[WEATHER, TIME], max_tokens=1500, temperature=0)
    am = first["choices"][0]["message"]
    tc = am["tool_calls"][0]
    follow = tmsgs + [dict(am, content=am.get("content") or ""), {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"temp_c": 21, "sky": "clear"})}]
    j = chat(url, follow, tools=[WEATHER, TIME], max_tokens=1500, temperature=0)
    u = j["usage"]
    cached = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    check("after the tool's result: answer", j["choices"][0]["finish_reason"] == "stop" and "21" in (j["choices"][0]["message"].get("content") or ""),
          str(j["choices"][0]["message"])[:300])
    print(f"info: the follow-up's prompt {u['prompt_tokens']}, cached {cached}")

    # stop strings, seed
    j = chat(url, [{"role": "user", "content": "Count from 1 to 20, separated by spaces, nothing else."}], max_tokens=1500, temperature=0, stop=["10"], reasoning_effort="off")
    t = j["choices"][0]["message"]["content"]
    check("stop string", "10" not in t and "9" in t, repr(t))
    a1 = chat(url, msgs, max_tokens=300, seed=42, reasoning_effort="off")["choices"][0]["message"]["content"]
    a2 = chat(url, msgs, max_tokens=300, seed=42, reasoning_effort="off")["choices"][0]["message"]["content"]
    check("same seed, same output", a1 == a2, f"{a1!r} / {a2!r}")

    # two at once
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        fs = [ex.submit(chat, url, [{"role": "user", "content": f"Name three {w}, one line."}], max_tokens=600, temperature=0) for w in ("rivers", "fruits")]
        outs = [f.result() for f in fs]
    check("two at once", all(o["choices"][0]["finish_reason"] == "stop" and o["choices"][0]["message"]["content"] for o in outs))

    # a cancelled request leaves the server answering
    status, (c, r) = post(url, dict(messages=[{"role": "user", "content": "Write a very long story about a dragon."}], max_tokens=4000), stream=True)
    r.fp.readline()
    c.close()
    time.sleep(1)
    j = chat(url, msgs, max_tokens=600, temperature=0, reasoning_effort="off")
    check("after a cancelled stream the server answers", j["choices"][0]["finish_reason"] == "stop")

    # a shared system prompt: the second request, with another last message, reuses it (a snapshot at the final message's start)
    sysmsg = "You are a careful assistant for a house. House rules follow.\n" + "".join(
        f"Rule {i}: the {['red', 'green', 'blue', 'amber', 'grey'][i % 5]} lamp in room {i * 7 % 97} is switched {['on', 'off'][i % 2]} at {i % 24:02d}:{i * 13 % 60:02d}.\n" for i in range(400))
    sys_tools = [WEATHER, TIME]
    q1 = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "What is the capital of France? One word."}]
    q2 = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "What is the capital of Italy? One word."}]
    kw = dict(tools=sys_tools, max_tokens=40, temperature=0, reasoning_effort="off")
    if a.snap_cold:
        j = chat(url, q2, **kw)
        txt = j["choices"][0]["message"].get("content") or ""
        want = open(a.snap_cold).read()
        check("cold server's answer to the second shared-system request equals the cached one", txt == want, f"{txt!r} vs {want!r}")
    else:
        j1 = chat(url, q1, **kw)
        j2 = chat(url, q2, **kw)
        u1, u2 = j1["usage"], j2["usage"]
        c2 = u2.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        txt = j2["choices"][0]["message"].get("content") or ""
        print(f"info: shared system prompt: first prompt {u1['prompt_tokens']}, second {u2['prompt_tokens']} cached {c2}")
        check("shared system prompt >= 4k tokens", u1["prompt_tokens"] >= 4096, str(u1["prompt_tokens"]))
        check("second request reuses the system part", c2 >= u2["prompt_tokens"] - 64 and c2 > 4000, f"cached {c2} of {u2['prompt_tokens']}")
        check("second answer sensible", "rome" in txt.lower(), repr(txt))
        if a.snap_out:
            open(a.snap_out, "w").write(txt)

    # prefill-only
    j = chat(url, [{"role": "user", "content": "A prompt to keep in a slot. " * 40}], max_tokens=0)
    check("prefill-only", j["usage"]["completion_tokens"] == 0 and j["choices"][0]["finish_reason"] == "length", str(j)[:300])

    # the end of a turn under the tool grammar, repeated
    bad = 0
    for seed in range(1, a.tools_rounds + 1):
        try:
            j = chat(url, [{"role": "user", "content": "Say hello in French. Do not use any tool."}], tools=[WEATHER, TIME], max_tokens=1500, seed=seed)
            ch = j["choices"][0]
            if ch["finish_reason"] not in ("stop", "tool_calls") or not (ch["message"].get("content") or ch["message"].get("tool_calls")):
                bad += 1
                print("  seed", seed, str(ch)[:200])
        except Exception as e:
            bad += 1
            print("  seed", seed, e)
    check(f"end of turn under the tool grammar x{a.tools_rounds}", bad == 0, f"{bad} bad")
    st, body = get(url, "/health")
    check("health after", st == 200)
    print("FAILED:" if FAILED else "all ok", FAILED if FAILED else "")
    return 1 if FAILED else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--tools-rounds", type=int, default=8)
    ap.add_argument("--snap-out", help="write the shared-system case's second answer here")
    ap.add_argument("--snap-cold", help="a file from --snap-out: on a fresh server, send only that request and compare")
    sys.exit(run(ap.parse_args()))
