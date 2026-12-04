"""Random requests with tools and random model outputs for Qwen 4's output parser. Everything is synthetic (words from a
fixed list, random numbers and Unicode); nothing here comes from a chat.

  from parse_fuzz import TOOLS, outputs
"""
import json
import random

import chat_fuzz
from chat_fuzz import WORDS, UNICODE, ESCAPES

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["file_path"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run it.", "parameters": {"type": "object", "properties": {
        "command": {"type": "string"}, "timeout_s": {"type": "number"}, "env": {"type": "object", "additionalProperties": {"type": "string"}},
        "background": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}}, "mode": {"type": "string", "enum": ["a", "b"]},
        "note": {"type": ["string", "null"]}, "any": {}}, "required": ["command", "background"]}}},
    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "set_reminder", "parameters": {"type": "object", "properties": {
        "when": {"type": "string"}, "count": {"type": "integer", "minimum": 1, "maximum": 99}, "ratio": {"type": "number"},
        "flag": {"type": "boolean"}, "nothing": {"type": "null"}, "choice": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        "pair": {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}]}}, "required": ["when", "count", "ratio", "flag", "nothing", "choice"]}}},
    {"type": "function", "function": {"name": "é", "parameters": {"type": "object", "properties": {"ü": {"type": "string"}, "a\"b": {"type": "integer"}}}}},
]
NAMES = [t["function"]["name"] for t in TOOLS]
PARAMS = {t["function"]["name"]: list(t["function"]["parameters"]["properties"]) for t in TOOLS}

THINK, ETHINK, CALL, ECALL = "<think>", "</think>", "<tool_call>", "</tool_call>"


def words(rng, n=None):
    n = rng.choice([0, 1, 1, 2, 3, 6, 15, 40]) if n is None else n
    out = []
    for _ in range(n):
        r = rng.random()
        out.append(rng.choice(UNICODE) if r < 0.1 else rng.choice(ESCAPES) if r < 0.17 else
                   rng.choice(["{", "}", "\"", "<", "</", "<tool", "<think", "|>", "<|", "[", "]", "'", "\\"]) if r < 0.22 else
                   rng.choice([THINK, ETHINK, CALL, ECALL, "<|im_end|>", "<|im_start|>", "<function=f>", "</function>", "<parameter=a>", "</parameter>"]) if r < 0.25
                   else rng.choice(WORDS))
        out.append(rng.choice([" ", " ", " ", "", "\n", "\t", "  ", "\n\n"]))
    return "".join(out)


def jvalue(rng, depth=0):
    r = rng.random()
    if r < 0.12:
        return rng.choice(["0", "-0", "7", "-12", "3.5", "1e5", "1E+2", "2.5e-3", "0.1", "100", "-0.0", "123456789012345678901234567890", "01", "1.", ".5", "+1", "1e", "-"])
    if r < 0.2:
        return rng.choice(["true", "false", "null", "True", "False", "None", "TRUE", "nul", "tru", "Tr", "Fa", "N", "none"])
    if r < 0.4:
        return json.dumps(words(rng, rng.choice([0, 1, 3])), ensure_ascii=rng.random() < 0.3)
    if r < 0.5:
        s = words(rng, rng.choice([0, 1, 3]))
        return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if depth > 3 or r < 0.7:
        return rng.choice(["{}", "[]", "[ ]", "{ }", "x", "", " ", "abc", "[1, 2", '{"a": 1', '{"a" 1}', "[1,]", '{"a":}', "[1 2]"])
    if r < 0.85:
        return "[" + rng.choice(["", " "]) + rng.choice([",", ", ", " ,"]).join(jvalue(rng, depth + 1) for _ in range(rng.choice([0, 1, 2, 3]))) + rng.choice(["]", "]", "]", "", " ]"]) 
    return "{" + rng.choice(["", " "]) + ",".join(json.dumps(rng.choice(WORDS)) + rng.choice([":", " : ", ": "]) + jvalue(rng, depth + 1) for _ in range(rng.choice([0, 1, 2]))) + rng.choice(["}", "}", "}", "", " }"])


def call_text(rng, names, params):
    name = rng.choice(names) if rng.random() < 0.9 else rng.choice(["", "nope", "read", "read_file ", " read_file", "READ_FILE", "é", "x" + rng.choice(names)])
    parts = [CALL if rng.random() < 0.97 else rng.choice(["", " ", "<tool_call"]), rng.choice(["\n", "\n", "\n", "", " \n", "\n\n"]), "<function=", name, ">", rng.choice(["\n", "\n", "\n", "", " \n", "\n\n"])]
    keys = list(params.get(name, [])) + ([rng.choice(WORDS)] if rng.random() < 0.15 else [])
    rng.shuffle(keys)
    for k in keys[:rng.choice([0, 1, 2, 3, 4, 6, 8])]:
        if rng.random() < 0.03:
            continue
        parts += ["<parameter=", k, ">", rng.choice(["\n", "\n", "\n", "", " "]), jvalue(rng) if rng.random() < 0.65 else words(rng, rng.choice([0, 1, 4])),
                  rng.choice(["\n", "\n", "\n", "", " \n"]), "</parameter>" if rng.random() < 0.96 else rng.choice(["", "</param>", "</parameter"]), rng.choice(["\n", "\n", "\n", "", "\n\n"])]
    parts += ["</function>" if rng.random() < 0.96 else rng.choice(["", "</function"]), rng.choice(["\n", "\n", "\n", "", "\n\n"]),
              ECALL if rng.random() < 0.95 else rng.choice(["", "</tool_call"])]
    return "".join(parts)


def clean(rng, names, params, with_calls=True):
    s = ""
    if rng.random() < 0.8:
        s += rng.choice([THINK, THINK, ""]) if False else ""
    r = rng.random()
    if r < 0.8:
        s += words(rng) + rng.choice([ETHINK, "\n" + ETHINK, ETHINK + "\n\n", "\n" + ETHINK + "\n\n", ETHINK])
    elif r < 0.9:
        s += words(rng) + rng.choice(["\n", ""])  # reasoning ended by the call
    if rng.random() < 0.7:
        s += words(rng) + rng.choice(["", "\n", "\n\n"])
    if with_calls and names and rng.random() < 0.7:
        for _ in range(rng.choice([1, 1, 2, 3])):
            s += call_text(rng, names, params) + rng.choice(["", "\n", "\n", "\n\n", " "])
    return s


def output(rng, names, params, with_calls=True):
    s = clean(rng, names, params, with_calls)
    for _ in range(rng.choice([0, 0, 0, 1, 1, 2])):
        r = rng.random()
        if r < 0.35 and s:
            s = s[:rng.randrange(len(s) + 1)]
        elif r < 0.55:
            i = rng.randrange(len(s) + 1)
            s = s[:i] + rng.choice([THINK, ETHINK, CALL, ECALL, "<|im_end|>", "\n", " ", "<function=read_file>", "</function>", "</parameter>", "<parameter=a>\n", words(rng, 2)]) + s[i:]
        elif r < 0.75:
            toks = [t for t in (THINK, ETHINK, CALL, ECALL, "</function>", "</parameter>", "<function=", "<parameter=") if t in s]
            if toks:
                t = rng.choice(toks)
                i = rng.choice([m for m in range(len(s)) if s.startswith(t, m)])
                s = s[:i] + s[i + len(t):]
        else:
            s += rng.choice(["", " ", "\n", "x", words(rng, 3), ECALL, ETHINK])
    return s


def outputs(n, seed, names=NAMES, params=PARAMS, with_calls=True):
    rng = random.Random(seed)
    return [output(rng, names, params, with_calls) for _ in range(n)]
