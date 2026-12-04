#!/usr/bin/env python3
"""MTP checks of eklow-server for Qwen 4 (stdlib only): the server needs --mtp. Request field "speculative": false decodes plain.

  mtp_check_qwen4.py --url http://127.0.0.1:18081 lossless [--n 300]
      the first four tokens of a short completion at temperature 1, with and without the draft (rounds of verify produce tokens 2-4):
      the two samples' two-sample chi-square over the strings
  mtp_check_qwen4.py --url ... speed [--entries 400] [--reps 3]
      a long prompt (the house shape: thousands of tokens in, a few hundred out), decode tokens a second as the server's usage
      timing gives them, with and without the draft
"""
import argparse
import collections
import concurrent.futures
import http.client
import json
import math
import time
import urllib.parse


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


def lossless(a):
    prompt = [{"role": "user", "content": "Name one animal that lives in the sea, then one that lives in a desert. Two words, nothing else."}]

    def one(spec):
        j = chat(a.url, dict(messages=prompt, max_tokens=4, reasoning_effort="off", speculative=spec))
        return j["choices"][0]["message"]["content"]

    res = {}
    for spec in (True, False):
        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            res[spec] = collections.Counter(ex.map(one, [spec] * a.n))
    keys = sorted(set(res[True]) | set(res[False]))
    chi, dof = 0.0, 0
    for k in keys:
        x, y = res[True][k], res[False][k]
        if x + y >= 10:
            chi += (x - y) ** 2 / (x + y)
            dof += 1
    print(f"distinct {len(keys)}; with draft top {res[True].most_common(4)}; without {res[False].most_common(4)}")
    # chi-square (equal sample sizes): sum (x-y)^2/(x+y) over cells with expected >= 5, dof - 1
    print(f"chi2 = {chi:.1f} on {dof - 1} degrees of freedom (a 5% critical value is about {dof - 1 + 1.645 * math.sqrt(2 * max(dof - 1, 1)):.0f})")


def speed(a):
    body = "\n".join(f"Entry {i}: the committee met on day {i * 7 % 365} and recorded item {i * 13}, note {(i * i) % 97}." for i in range(a.entries))
    prompt = [{"role": "user", "content": body + "\n\nFor the first 40 entries, output a JSON array of objects {\"entry\": n, \"day\": d}. Nothing else."}]
    for spec in (False, True, False, True):
        for rep in range(a.reps):
            t = time.time()
            j = chat(a.url, dict(messages=prompt, max_tokens=500, reasoning_effort="off", temperature=1, speculative=spec))
            u = j["usage"]
            print(f"speculative={spec}: {time.time() - t:.1f} s, usage {u}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("mode", choices=["lossless", "speed"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--entries", type=int, default=400)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    {"lossless": lossless, "speed": speed}[a.mode](a)
