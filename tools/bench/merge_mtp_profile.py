#!/usr/bin/env python3
"""A 41st row for a Qwen 4 routing profile: the MTP block's expert counts (eklow-engine-mtp-qwen4 accept with EKLOW_MTP_ROUTING_OUT) scaled to the
trunk rows' total, so that the placement ranks its experts against the trunk's.  merge_mtp_profile.py PROFILE.json ROUTING.json OUT.json"""
import json, sys
p = json.load(open(sys.argv[1]))
m = json.load(open(sys.argv[2]))["mtp"]
rows = p["decode"]
target = sum(rows[0])
s = sum(m)
row = [int(round(c * target / s)) for c in m]
p["decode"] = rows[:40] + [row]
p["source"] = str(p.get("source", "")) + " + the MTP block's routing (layer 40) from eklow-engine-mtp-qwen4 accept"
json.dump(p, open(sys.argv[3], "w"))
print("layer 40 row: sum", sum(row), "max", max(row), "of", len(row), "experts")
