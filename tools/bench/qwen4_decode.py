#!/usr/bin/env python3
"""A house-shaped Qwen 4 request through eklow-server (stdlib only): a long system prompt (a document of --kb KB of the eklow-bench corpus
and two tool definitions), a user turn that makes the model think and then call a tool, temperature 1, up to --max-tokens out. The first
request is cold (the prompt's prefill time is the server's log line for it); the others share the prefix with other questions, so their
decode is what the log's per-request line reports ("decode N tok/s | draft X tokens/verify"). Prints each request's wall time and usage.

  qwen4_decode.py --url http://127.0.0.1:18081 --doc ~/eklow-bench/data/doc-32768.txt --kb 40 --n 6
"""
import argparse
import http.client
import json
import time
import urllib.parse

TOOLS = [
    {"type": "function", "function": {"name": "search_notes", "description": "Search the user's notes for a phrase and return matching titles.",
                                       "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the workspace.",
                                       "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
QUESTIONS = ["Find my notes about the function index parameter discussed above and tell me which file to read next.",
             "Search the notes for anything about arrays and then read the most relevant file.",
             "Look up notes on callbacks in the text above; use the tools to get the details.",
             "I need the source file that defines getFullName; search for it with the tools.",
             "Search my notes for 'map' and report what you find, using the tools.",
             "Use the tools to look for notes on the W3 School example mentioned above.",
             "Search for notes on iteration over objects and read what matches.", "Find notes on persons arrays with the tools."]


def chat(url, body):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse()
    j = json.loads(r.read())
    c.close()
    if r.status != 200:
        raise RuntimeError(j)
    return j


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--doc", required=True)
    ap.add_argument("--kb", type=int, default=40)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--offset-kb", type=int, default=0, help="start the document slice this many KB in (another cold prompt)")
    a = ap.parse_args()
    doc = open(a.doc).read()[a.offset_kb * 1000 : (a.offset_kb + a.kb) * 1000]
    system = "You are a careful assistant with access to tools. The user's reference text follows.\n\n" + doc
    for i in range(a.n):
        t = time.time()
        j = chat(a.url, dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": QUESTIONS[i % len(QUESTIONS)]}], tools=TOOLS,
                             max_tokens=a.max_tokens, temperature=1, reasoning_effort="high"))
        m = j["choices"][0]["message"]
        print(f"request {i}: {time.time() - t:.1f} s, finish {j['choices'][0]['finish_reason']}, tool_calls {len(m.get('tool_calls') or [])}, usage {j['usage']}", flush=True)
