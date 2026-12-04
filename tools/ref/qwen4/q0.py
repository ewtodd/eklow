#!/usr/bin/env python3
"""Qwen 4 35B-A3B's Q0 ground truth from llama.cpp 59b71652 (DECISIONS 2026-12-03): the chat template and output
parser cases, the tokenizer strings, and the forward prompts. Every case is synthetic or eklow's own public text.
After Inkling's m0.py (removed with Inkling, DECISIONS 2026-12-04).

  q0.py cases   OUT_DIR             write cases.json (template + parser) and strings.json (tokenizer)
  q0.py prompts OUT_DIR ORACLE GGUF render the forward requests with eklow-chat-oracle, cut to length, and
                                    write prompts/NAME.txt (the rendered prompt) and prompts.json (name, tokens wanted)

The forward prompts are chat requests rendered by llama-server's own path:
  short   one user question                                         ~70 tokens
  tools   a tool loop: tools, a call, a file's text as its result   ~1.6k
  long    a document question                                       ~12k
  deep    the same, longer                                          ~33k
The documents are DECISIONS.md and source files of eklow at a fixed commit (DOC_REV).
Qwen 4's template: <|im_start|>role ... <|im_end|>; the system turn always opens "Reasoning effort is set to EFFORT."
(xhigh, high, low, off); the generation prompt is "<|im_start|>assistant\n<think>" (plus "</think>" for off); a tool
call is <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>.
"""
import json
import os
import subprocess
import sys

DOC_REV = "cc9e886"  # eklow's commit whose public files the long prompts quote
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def git_show(path):
    return subprocess.run(["git", "-C", REPO, "show", f"{DOC_REV}:{path}"], check=True, capture_output=True,
                          text=True).stdout


SYSTEM = ("You are a careful assistant working in a user's home directory. Use the tools to look at files before "
          "answering questions about them. Keep answers short.")

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file and return its contents with line numbers.",
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string", "description": "Absolute path of the file."},
            "offset": {"type": "integer", "description": "First line to read (1-based).", "minimum": 1},
            "limit": {"type": "integer", "description": "Number of lines to read."}},
            "required": ["file_path"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Replace one exact string in a file with another.",
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "old_string": {"type": "string", "description": "Text to find; must occur exactly once."},
            "new_string": {"type": "string"},
            "replace_all": {"type": "boolean", "default": False}},
            "required": ["file_path", "old_string", "new_string"]}}},
    {"type": "function", "function": {
        "name": "run_command", "description": "Run a shell command and return its output (stdout and stderr).",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_s": {"type": "number", "description": "Seconds before the command is killed."},
            "env": {"type": "object", "additionalProperties": {"type": "string"}},
            "mode": {"type": "string", "enum": ["foreground", "background"]}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "The current local time.",
        "parameters": {"type": "object", "properties": {}}}},
]

TOOLS_ODD = [
    {"type": "function", "function": {"name": "no_params"}},
    {"type": "function", "function": {
        "name": "météo_lookup", "description": "Wetter für eine Stadt — «prévisions» 天気 🌦",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "array", "items": {"type": "integer"}, "maxItems": 7},
            "units": {"type": ["string", "null"], "enum": ["metric", "imperial", None]},
            "nested": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "boolean"}}}},
            "required": ["city"]}}},
]


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def u(text):
    return {"role": "user", "content": text}


def a(text, reasoning=None, calls=None):
    m = {"role": "assistant", "content": text}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if calls is not None:
        m["tool_calls"] = calls
    return m


def t(cid, text, name=None):
    m = {"role": "tool", "tool_call_id": cid, "content": text}
    if name is not None:
        m["name"] = name
    return m


S = {"role": "system", "content": SYSTEM}

ODD_ARGS = {"zeta": 1, "alpha": "quote \" backslash \\ newline \n tab \t", "Beta": [1, 2.5, -3e-05, 1e+20, None, True],
            "nested": {"z": {}, "a": [], "é": "ünïcödé ✓ 日本語 😀"}, "big": 12345678901234567890, "float1": 1.0,
            "slash": "a/b</script>", "ctrl": "\u0001\u001f", "emptystr": ""}

TOOL_OUT = (
    '<|message_model|><|content_thinking|>The user wants the size of the file. I should read it first.<|end_message|>'
    '<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"file_path":"/home/u/notes.txt"}}'
    '<|end_message|>')



def tc(name, **args):
    """One tool call as Qwen 4 writes it."""
    s = f"<tool_call>\n<function={name}>\n"
    for k, v in args.items():
        s += f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
    return s + "</function>\n</tool_call>"


END = ""  # llama-server stops at <|im_end|> and does not parse it (one case below keeps it)
CALL_READ = tc("read_file", file_path="/home/u/notes.txt")
CALL_TIME = tc("get_time")


def cases():
    c = []

    def add(cid, request, outputs=()):
        c.append({"id": cid, "request": request, "outputs": list(outputs)})

    add("user-only", {"messages": [u("Hello!")]},
        ["A greeting.</think>Hi! How can I help?" + END,
         "Hi! The stop token as text.<|im_end|>",
         "Hi there." + END,
         "Unfinished thought, cut by the token limit",
         "one</think>two</think>three" + END,
         "No think close at all, just text." + END,
         "</think>",
         "<think>nested</think>text" + END,
         "Text with <|im_start|> inside? and more" + END,
         "thought</think>\n\n  spaced answer \n" + END,
         ""])
    add("system-user", {"messages": [S, u("What is 2+2?")]})
    add("two-systems", {"messages": [S, {"role": "system", "content": "Second system message."}, u("Hi")]})
    add("developer-role", {"messages": [{"role": "developer", "content": "Dev rules."}, u("Hi")]})
    add("system-late", {"messages": [u("Hi"), a("Hello."), {"role": "system", "content": "Be brief."}, u("Bye")]})
    add("multi-turn", {"messages": [S, u("Name a prime."), a("7."), u("Another?"), a("11."), u("And one more.")]})
    add("history-reasoning", {"messages": [S, u("Is 91 prime?"), a("No: 91 = 7 × 13.", reasoning="91/7 = 13."),
                                           u("And 97?")]})
    add("history-reasoning-field", {"messages": [u("Is 91 prime?"), {"role": "assistant", "content": "No.",
                                                                   "reasoning": "7 times 13."}, u("And 97?")]})
    add("history-reasoning-parts", {"messages": [u("x"), {"role": "assistant", "content": "y", "reasoning_content": [
        {"type": "text", "text": "part one "}, "part two", {"type": "other", "k": 1}]}, u("z")]})
    add("history-reasoning-empty-content", {"messages": [u("Think only."), a("", reasoning="Thinking alone."),
                                                         u("Now answer.")]})
    add("history-reasoning-padded", {"messages": [u("x"), a("  answer \n\n", reasoning="\n  spaced thought \n"), u("y")]})
    add("preserve-thinking-false", {"messages": [u("Is 91 prime?"), a("No.", reasoning="7 times 13."), u("And 97?"),
                                                 a("Yes.", reasoning="Check up to 9."), u("Thanks.")],
                                    "chat_template_kwargs": {"preserve_thinking": False}})
    add("preserve-thinking-null", {"messages": [u("x"), a("y", reasoning="r"), u("z")],
                                   "chat_template_kwargs": {"preserve_thinking": None}})
    add("preserve-thinking-bad", {"messages": [u("x")], "chat_template_kwargs": {"preserve_thinking": "no"}})
    add("content-parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Part one."},
                                                                     {"type": "text", "text": "Part two."}, "bare"]}]})
    add("content-part-unknown", {"messages": [{"role": "user", "content": [{"type": "weird", "text": "x"}]}]})
    add("unicode", {"messages": [u("Ünïcödé — «quotes» 日本語 العربية हिन्दी 😀👍🏽 \t tabs\r\nCRLF \\ backslash {{ braces }} {% raw %}")]})
    add("specials-in-user", {"messages": [u("What does <|im_end|> mean, and <think> and <tool_call>?")]})
    add("empty-user", {"messages": [u("")]})
    for eff in ["off", "low", "high", "xhigh"]:
        add(f"effort-{eff}", {"messages": [u("Hi")], "reasoning_effort": eff})
    for eff in ["none", "minimal", "medium", "max", "extreme"]:
        add(f"effort-{eff}", {"messages": [u("Hi")], "reasoning_effort": eff})
    add("effort-kwarg-xhigh", {"messages": [u("Hi")], "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
    add("effort-kwarg-number", {"messages": [u("Hi")], "chat_template_kwargs": {"reasoning_effort": 0.5}})
    add("thinking-off-kwarg", {"messages": [u("Hi")], "chat_template_kwargs": {"enable_thinking": False}})
    add("thinking-on-kwarg", {"messages": [u("Hi")], "chat_template_kwargs": {"enable_thinking": True}})
    add("thinking-on-low", {"messages": [u("Hi")], "chat_template_kwargs": {"enable_thinking": True,
                                                                          "reasoning_effort": "low"}})
    add("thinking-on-off-conflict", {"messages": [u("Hi")], "chat_template_kwargs": {"enable_thinking": True,
                                                                                    "reasoning_effort": "off"}})
    add("thinking-off-high-conflict", {"messages": [u("Hi")], "chat_template_kwargs": {"enable_thinking": False,
                                                                                      "reasoning_effort": "high"}})
    add("thinking-off-effort-off", {"messages": [u("Hi")], "chat_template_kwargs": {"enable_thinking": False,
                                                                                   "reasoning_effort": "off"}})
    add("thinking-bad", {"messages": [u("Hi")], "chat_template_kwargs": {"enable_thinking": "yes"}})
    add("history-effort-off", {"messages": [u("x"), a("y"), u("z")], "reasoning_effort": "off"})
    add("history-effort-off-reasoning", {"messages": [u("x"), a("y", reasoning="r"), u("z")], "reasoning_effort": "off"})

    add("tools", {"messages": [S, u("How long is /home/u/notes.txt?")], "tools": TOOLS},
        ["I should read it first.</think>" + CALL_READ + END,
         "</think>" + tc("read_file", file_path="/a b/ü.txt", offset=3, limit=10) + END,
         "Let me check.\n\n" + tc("run_command", command="wc -l /home/u/notes.txt", env={"LC_ALL": "C"},
                                  mode="foreground", timeout_s=2.5) + END,
         tc("get_time") + "\n" + tc("read_file", file_path="/x") + END,
         "No tool needed.</think>I cannot tell without reading it." + END,
         tc("edit_file", file_path="/f", old_string='a\nb "q"', new_string="✓ é", replace_all=True) + END,
         "<tool_call>\n<function=read_file>\n<parameter=file_path>\n/trunc",
         "<tool_call>\n<function=read_file>\n<parameter=file_path>\n/x\n</parameter>\n</function>\n</tool_call",
         "<tool_call>\n<function=read_file>\n</function>\n</tool_call>" + END,
         "<tool_call>\n<function=read_file>\n<parameter=path>\n/wrong-key\n</parameter>\n</function>\n</tool_call>" + END,
         tc("unknown_tool") + END,
         "<tool_call>\n<function=read_file>\n<parameter=file_path>\n\n/x\n\n</parameter>\n</function>\n</tool_call>" + END,
         "<tool_call>\n<function=run_command>\n<parameter=command>\necho '<parameter=x>' </function>\n</parameter>\n</function>\n</tool_call>" + END,
         "<tool_call>\n<function=read_file>\n<parameter=offset>\nnot a number\n</parameter>\n</function>\n</tool_call>" + END,
         "<tool_call>\n<function=run_command>\n<parameter=env>\n{\"A\": \"b\"}\n</parameter>\n</function>\n</tool_call>" + END,
         "<tool_call>\n<function=run_command>\n<parameter=env>\n{bad json\n</parameter>\n</function>\n</tool_call>" + END,
         "<tool_call>{\"name\": \"get_time\", \"arguments\": {}}</tool_call>" + END,
         "<tool_call>\n<function=get_time>\n</function>\n</tool_call>" + END])
    add("tools-parallel", {"messages": [S, u("Time, and read /x.")], "tools": TOOLS, "parallel_tool_calls": True},
        [tc("get_time") + tc("read_file", file_path="/x") + END,
         "Two calls.</think>" + tc("get_time") + "\n" + tc("get_time") + END])
    add("tools-required", {"messages": [u("Time?")], "tools": TOOLS, "tool_choice": "required"},
        [tc("get_time") + END, "Must call.</think>" + tc("get_time") + END])
    add("tools-none", {"messages": [u("Time?")], "tools": TOOLS, "tool_choice": "none"},
        ["I will not call a tool." + END, tc("get_time") + END])
    add("tools-named", {"messages": [u("Time?")], "tools": TOOLS,
                        "tool_choice": {"type": "function", "function": {"name": "get_time"}}}, [tc("get_time") + END])
    add("tools-odd", {"messages": [u("Weather?")], "tools": TOOLS_ODD},
        [tc("météo_lookup", city="Zürich", days=[1, 2], units=None, nested={"a": 1e-3, "b": False}) + END,
         tc("no_params") + END])
    add("tools-flat-spec", {"messages": [u("x")], "tools": [TOOLS[3]["function"]]})
    add("tools-bad-spec", {"messages": [u("x")], "tools": ["get_time"]})
    add("tools-system-effort", {"messages": [S, u("x")], "tools": TOOLS, "reasoning_effort": "low"})
    loop = [S, u("How long is /home/u/notes.txt?"),
            a("", reasoning="Read it first.", calls=[call("c1", "read_file", {"file_path": "/home/u/notes.txt"})]),
            t("c1", "1\tfirst line\n2\tsecond line\n"),
            a("It has 2 lines.")]
    add("tool-loop", {"messages": loop + [u("Thanks. Now the time?")], "tools": TOOLS}, [tc("get_time") + END])
    add("tool-loop-open", {"messages": loop[:4], "tools": TOOLS}, ["It has 2 lines." + END])
    add("tool-result-named", {"messages": [u("t?"), a(None, calls=[call("x9", "get_time", {})]),
                                           t("x9", "12:00", name="get_time")], "tools": TOOLS})
    add("tool-result-unmatched-id", {"messages": [u("t?"), a(None, calls=[call("x9", "get_time", {})]),
                                                  t("other", "12:00")], "tools": TOOLS})
    add("tool-calls-parallel-history", {"messages": [u("both"), a("Doing both.", calls=[
        call("p1", "get_time", {}), call("p2", "read_file", {"file_path": "/x", "limit": 5})]),
        t("p1", "12:00"), t("p2", "1\tx")], "tools": TOOLS})
    add("tool-results-reordered", {"messages": [u("both"), a("", calls=[
        call("p1", "get_time", {}), call("p2", "read_file", {"file_path": "/x"})]),
        t("p2", "second"), t("p1", "first")], "tools": TOOLS})
    add("tool-results-no-id", {"messages": [u("both"), a("", calls=[
        call("p1", "get_time", {}), call("p2", "read_file", {"file_path": "/x"})]),
        {"role": "tool", "content": "second"}, {"role": "tool", "content": "first"}], "tools": TOOLS})
    add("tool-result-parts", {"messages": [u("t?"), a("", calls=[call("x9", "get_time", {})]),
                                           {"role": "tool", "tool_call_id": "x9", "content": [
                                               {"type": "text", "text": "12:"}, {"type": "text", "text": "00"}]}],
                              "tools": TOOLS})
    add("tool-call-odd-args", {"messages": [u("odd"), a(None, calls=[call("o1", "run_command", ODD_ARGS)]),
                                            t("o1", "ok")], "tools": TOOLS})
    add("tool-call-arg-order", {"messages": [u("order"), a(None, calls=[call("o2", "edit_file", {
        "new_string": "b", "file_path": "/f", "old_string": "a", "Zed": 1, "_u": 2})]), t("o2", "ok")], "tools": TOOLS})
    add("tool-call-string-args", {"messages": [u("s"), a(None, calls=[{"id": "s1", "type": "function", "function": {
        "name": "get_time", "arguments": ""}}]), t("s1", "ok")], "tools": TOOLS})
    add("tool-call-bad-args", {"messages": [u("s"), a(None, calls=[{"id": "s1", "type": "function", "function": {
        "name": "get_time", "arguments": "[1]"}}]), t("s1", "ok")], "tools": TOOLS})
    add("tool-error-content", {"messages": [u("x"), a(None, calls=[call("e1", "read_file", {"file_path": "/nope"})]),
                                            t("e1", "Error: no such file")], "tools": TOOLS})
    add("assistant-name", {"messages": [u("x"), {"role": "assistant", "name": "helper", "content": "named"}, u("y")]})
    add("continue-content", {"messages": [u("Count to five."), a("1, 2, 3")]}, [", 4, 5." + END])
    add("continue-reasoning", {"messages": [u("Count to five."), a("", reasoning="Start counting")]})
    add("no-gen-prompt", {"messages": [u("x")], "add_generation_prompt": False})
    add("response-format", {"messages": [u("JSON please")], "response_format": {"type": "json_object"}},
        ['{"a": 1}' + END])
    add("tools-empty-array", {"messages": [u("x")], "tools": []})
    add("image-part", {"messages": [{"role": "user", "content": [{"type": "text", "text": "look"},
                                                                  {"type": "image_url", "image_url": {"url": "x"}}]}]})
    return c


STRINGS = [
    "", " ", "  ", "\n", "\n\n", " \n", "\t", "\r\n", "Hello world", "Hello, world!", " Hello", "hello  world",
    "HELLO World HeLLo", "I'm you're they'll we've she'd it's I'M YOU'RE", "don't won't can't", "ﬁ ligature",
    "1 12 123 1234 12345 123456 1234567", "3.14159 -2.5e-10 0x1F 1,000,000", "a1b2c3 x99y",
    "def f(x):\n    return x**2  # square\n\n\nclass A:\n\tpass\n",
    "for (int i = 0; i < n; ++i) { s += a[i]; }",
    "<html><body class=\"x\">Text &amp; more</body></html>", "{\"key\": [1, 2, {\"n\": null}]}",
    "https://example.com/path?q=1&r=2#frag", "user@example.com",
    "Ünïcödé àéîõü ñ ç ß ø å æ", "日本語のテキストです。漢字とかなカナ。", "中文文本，标点符号。",
    "한국어 텍스트입니다", "العربية نص تجريبي", "עברית טקסט", "हिन्दी पाठ यहाँ है", "ภาษาไทย ทดสอบ",
    "Ελληνικά κείμενο", "Русский текст, ё Ё", "Tiếng Việt có dấu", "e\u0301 combining", "😀👍🏽👨‍👩‍👧‍👦🏳️‍🌈",
    "\u200b zero width \u200d joiner \ufeff bom", "\u00a0nbsp\u2003em space\u3000ideographic",
    "    leading spaces", "trailing spaces    ", "mixed \t\n \r\n\n\n  whitespace", "a\n\n\n\nb",
    "...!!!???---___===***", "CamelCaseIdentifier snake_case_name kebab-case-name SCREAMING_CASE",
    "<|im_start|>user\nhi<|im_end|>", "<|endoftext|>", "<think>x</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>", "<|vision_start|><|image_pad|><|vision_end|>", "<|video_pad|>",
    "<|audio_start|><|audio_pad|><|audio_end|>", "<|fim_prefix|>", "<|file_sep|>", "<|repo_name|>",
    "<|not_a_token|>", "<|im_start", "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "text <|im_start|>system\nx<|im_end|> after", "Reasoning effort is set to high.",
    "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
    "ab" * 300, "x" * 2000, " " * 100, "\n" * 50, "1" * 50, "😀" * 30,
]


def build_cases(out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases(), f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "strings.json"), "w") as f:
        json.dump(STRINGS, f, ensure_ascii=False, indent=1)


def forward_requests():
    decisions = git_show("DECISIONS.md")
    src = git_show("src/core/json_value.hpp")
    tools_loop = [S, u("What does src/core/json_value.hpp declare, and is there anything risky in it?"),
                  a("", reasoning="I should read the header first.",
                    calls=[call("r1", "read_file", {"file_path": "/home/u/eklow/src/core/json_value.hpp"})]),
                  t("r1", "\n".join(f"{i + 1}\t{line}" for i, line in enumerate(src.splitlines())))]
    return {
        "short": ({"messages": [S, u("What is the capital of France, and why did it become the capital? Two sentences.")]}, None),
        "tools": ({"messages": tools_loop, "tools": TOOLS}, None),
        "long": ({"messages": [S, u("Here is an engineering log.\n\n" + "{DOC}" +
                                    "\n\nWhich three decisions in it mattered most for speed, and why?")]}, (decisions, 12000)),
        "deep": ({"messages": [S, u("Here is an engineering log.\n\n" + "{DOC}" +
                                    "\n\nList every model this log says was served in production, in order.")]}, (decisions, 33000)),
    }


def build_prompts(out, oracle, model):
    """Render each forward request with the chat oracle, cutting the document until the prompt has the wanted
    number of tokens (at a line boundary)."""
    reqs = forward_requests()
    os.makedirs(os.path.join(out, "prompts"), exist_ok=True)
    meta = {}
    for name, (req, doc) in reqs.items():
        def render(text):
            r = json.loads(json.dumps(req).replace("{DOC}", json.dumps(text)[1:-1])) if doc else req
            path = os.path.join(out, "prompts", f"{name}.case.json")
            with open(path, "w") as f:
                json.dump([{"id": name, "request": r}], f, ensure_ascii=False)
            res = os.path.join(out, "prompts", f"{name}.result.json")
            subprocess.run([oracle, "--model", model, "--cases", path, "--out", res], check=True, capture_output=True)
            with open(res) as f:
                return json.load(f)[0]
        if doc:
            text, want = doc
            lines = text.splitlines(keepends=True)
            lo, hi = 1, len(lines)
            while lo < hi:  # the most lines whose prompt is at most `want` tokens
                mid = (lo + hi + 1) // 2
                if len(render("".join(lines[:mid]))["prompt_tokens"]) <= want:
                    lo = mid
                else:
                    hi = mid - 1
            r = render("".join(lines[:lo]))
        else:
            r = render(None)
        with open(os.path.join(out, "prompts", f"{name}.txt"), "w") as f:
            f.write(r["prompt"])
        meta[name] = {"tokens": len(r["prompt_tokens"])}
        print(name, meta[name]["tokens"], "tokens")
    with open(os.path.join(out, "prompts.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "cases":
        build_cases(sys.argv[2])
    elif len(sys.argv) >= 5 and sys.argv[1] == "prompts":
        build_prompts(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
