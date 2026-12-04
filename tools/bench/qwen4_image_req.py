#!/usr/bin/env python3
"""One chat request with a synthetic image (a gradient PNG of --w x --h made with zlib; stdlib only), for the vision tower's buffers under the lowest-free-memory log.
  qwen4_image_req.py --url http://127.0.0.1:18081 [--w 1344 --h 1008]"""
import argparse, base64, http.client, json, struct, urllib.parse, zlib


def png(w, h):
    raw = b"".join(b"\0" + bytes(((x * 255 // w), (y * 255 // h), ((x + y) * 255 // (w + h))) [i % 3] for x in range(w) for i in range(3)) for y in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b"")


ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:18081")
ap.add_argument("--w", type=int, default=1344)
ap.add_argument("--h", type=int, default=1008)
a = ap.parse_args()
uri = "data:image/png;base64," + base64.b64encode(png(a.w, a.h)).decode()
body = dict(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "Describe this image in one sentence."}]}],
            max_tokens=48, temperature=0, reasoning_effort="off")
u = urllib.parse.urlparse(a.url)
c = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
r = c.getresponse()
d = r.read()
print(r.status, d[:300])
