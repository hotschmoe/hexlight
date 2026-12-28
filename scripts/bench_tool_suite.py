#!/usr/bin/env python3
"""33-case coding-agent tool & protocol benchmark suite for hexlight NPU server."""

import argparse
import http.client
import json
import sys
import time
import urllib.request


BASE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {"type": "integer", "description": "Optional start line"},
                    "end_line": {"type": "integer", "description": "Optional end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace target text inside a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "cwd": {"type": "string"},
                },
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search pattern across files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "recursive": {"type": "boolean"},
                    "case_sensitive": {"type": "boolean"},
                    "filter": {
                        "type": "object",
                        "properties": {
                            "ext": {"type": "string"},
                            "max_depth": {"type": "integer"},
                        },
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List entries inside a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Show git working tree status.",
            "parameters": {
                "type": "object",
                "properties": {"repo": {"type": "string"}},
                "required": ["repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show git diff for a path or ref.",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch contents of an HTTP URL.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
]


def wait_health(base, timeout_s=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2.0) as r:
                d = json.loads(r.read().decode("utf-8"))
                if r.status == 200 and d.get("status") == "ok":
                    return d
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server health check timed out")


def get_json(base, path):
    with urllib.request.urlopen(f"{base}{path}", timeout=15.0) as r:
        return json.loads(r.read().decode("utf-8"))


def post_chat(host, port, body, timeout):
    t0 = time.perf_counter()
    if body.get("stream"):
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200, f"HTTP {resp.status}"
        ttft_ms = None
        frames = []
        done = False
        while True:
            line = resp.fp.readline()
            if not line:
                break
            s = line.decode("utf-8", errors="replace").strip()
            if not s.startswith("data:"):
                continue
            val = s[5:].strip()
            if val == "[DONE]":
                done = True
                break
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            frames.append(json.loads(val))
        total_ms = (time.perf_counter() - t0) * 1000.0
        conn.close()
        return {"stream": True, "frames": frames, "done": done, "ttft_ms": ttft_ms or total_ms,
                "total_ms": total_ms}
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode("utf-8"))
    total_ms = (time.perf_counter() - t0) * 1000.0
    res["_total_ms"] = total_ms
    return res


def parse_calls(msg):
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = json.loads(fn.get("arguments", "{}"))
        out.append((fn.get("name", ""), args))
    return out


def run_case(host, port, timeout, cid, name, payload, check_fn):
    try:
        r = post_chat(host, port, payload, timeout)
        ok, detail = check_fn(r)
        if r.get("stream"):
            usage = {}
            for f in r["frames"]:
                if f.get("usage"):
                    usage = f["usage"]
            comp = usage.get("completion_tokens", 0)
            ms = r["total_ms"]
            ttft = r["ttft_ms"]
        else:
            comp = r.get("usage", {}).get("completion_tokens", 0)
            ms = r["_total_ms"]
            ttft = ms
        tps = (comp * 1000.0 / ms) if (comp > 0 and ms > 0) else 0.0
        return ok, detail, comp, ms, ttft, tps
    except Exception as e:
        return False, f"EXC: {e}", 0, 0.0, 0.0, 0.0


def build_cases():
    m = "qwen4-35b-a3b-exl3-v3-24gb"
    cases = []

    def add(name, msgs, check_fn, tools=BASE_TOOLS, effort="low", stream=False, max_tokens=256):
        payload = {
            "model": m,
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "messages": msgs,
        }
        if tools is not None:
            payload["tools"] = tools
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        cases.append((len(cases) + 1, name, payload, check_fn))

    def chk_call(exp_name, pred):
        def _f(r):
            c = r["choices"][0]
            calls = parse_calls(c["message"])
            if c.get("finish_reason") != "tool_calls" or not calls:
                return False, f"finish={c.get('finish_reason')} calls={calls}"
            nm, args = calls[0]
            if nm != exp_name or not pred(args):
                return False, f"got {nm}({args})"
            return True, f"{nm} ok"
        return _f

    # 1-10: Core single-tool calls
    add("single_read_file", [{"role": "user", "content": "Read src/app.cpp using read_file."}],
        chk_call("read_file", lambda a: "src/app.cpp" in a.get("path", "")))
    add("single_write_file", [{"role": "user", "content": "Use write_file to write 'hi' to notes.txt."}],
        chk_call("write_file", lambda a: a.get("path") == "notes.txt" and "hi" in a.get("content", "")))
    add("single_edit_file", [{"role": "user", "content": "Use edit_file on cfg.h to replace FOO with BAR."}],
        chk_call("edit_file", lambda a: a.get("path") == "cfg.h" and a.get("target") == "FOO" and a.get("replacement") == "BAR"))
    add("single_run_command", [{"role": "user", "content": "Run `pytest -q` using run_command."}],
        chk_call("run_command", lambda a: "pytest" in a.get("cmd", "")))
    add("single_grep_search", [{"role": "user", "content": "Search for HTLC_MAGIC across repo with grep_search."}],
        chk_call("grep_search", lambda a: a.get("pattern") == "HTLC_MAGIC"))
    add("single_list_dir", [{"role": "user", "content": "List the files inside docs using list_dir."}],
        chk_call("list_dir", lambda a: a.get("path") == "docs"))
    add("single_git_status", [{"role": "user", "content": "Check git status for '.' with git_status."}],
        chk_call("git_status", lambda a: "repo" in a))
    add("single_git_diff", [{"role": "user", "content": "Show git diff for main.cpp via git_diff."}],
        chk_call("git_diff", lambda a: "main.cpp" in a.get("target", "")))
    add("single_delete_file", [{"role": "user", "content": "Delete old.tmp using delete_file."}],
        chk_call("delete_file", lambda a: a.get("path") == "old.tmp"))
    add("single_web_fetch", [{"role": "user", "content": "Fetch https://example.com with web_fetch."}],
        chk_call("web_fetch", lambda a: a.get("url") == "https://example.com"))

    # 11-18: Typed & escaping arguments
    add("typed_int_lines", [{"role": "user", "content": "Read lines 10 to 45 of lib.c via read_file."}],
        chk_call("read_file", lambda a: a.get("start_line") == 10 and a.get("end_line") == 45 and isinstance(a.get("start_line"), int)))
    add("typed_bool_flags", [{"role": "user", "content": "Call grep_search for TODO with recursive=true and case_sensitive=false."}],
        chk_call("grep_search", lambda a: a.get("recursive") is True and a.get("case_sensitive") is False))
    add("typed_array_paths", [{"role": "user", "content": 'Call grep_search for ERR across exact paths ["src/a.cpp", "src/b.cpp"].'}],
        chk_call("grep_search", lambda a: a.get("paths") == ["src/a.cpp", "src/b.cpp"]))
    add("typed_nested_obj", [{"role": "user", "content": 'Call grep_search for MEM with filter {"ext": ".cpp", "max_depth": 3}.'}],
        chk_call("grep_search", lambda a: isinstance(a.get("filter"), dict) and a["filter"].get("ext") == ".cpp" and a["filter"].get("max_depth") == 3))
    add("esc_multiline_quotes", [{"role": "user", "content": 'Use write_file on hello.c with exact content:\n#include <stdio.h>\nint main(){printf("ok\\n");return 0;}'}],
        chk_call("write_file", lambda a: a.get("path") == "hello.c" and 'printf("ok' in a.get("content", "")))
    add("esc_braces_indent", [{"role": "user", "content": 'Use edit_file on a.py to replace `    x = {"k": 1}` with `    x = {"k": 2}`.'}],
        chk_call("edit_file", lambda a: "1" in a.get("target", "") and "2" in a.get("replacement", "")))
    add("esc_win_path", [{"role": "user", "content": r'Read C:\Users\dev\repo\src\main.cpp via read_file.'}],
        chk_call("read_file", lambda a: "main.cpp" in a.get("path", "") and "Users" in a.get("path", "")))
    add("esc_regex_dollar", [{"role": "user", "content": r'Call grep_search with pattern `\$HOME/bin/.*`.'}],
        chk_call("grep_search", lambda a: "HOME" in a.get("pattern", "")))

    # 19-24: Multi-turn tool_result -> next tool / final answer (exercises prefix cache)
    add("mt_read_answer", [
        {"role": "user", "content": "Read server.json to find the port number."},
        {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"server.json"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"port": 19443}'},
    ], lambda r: (r["choices"][0]["finish_reason"] == "stop" and "19443" in (r["choices"][0]["message"].get("content") or ""), "final 19443"))
    add("mt_chain_read", [
        {"role": "user", "content": "Read a.txt and follow any redirect filename inside it."},
        {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "Please read b.txt next."},
    ], chk_call("read_file", lambda a: "b.txt" in a.get("path", "")))
    add("mt_test_to_edit", [
        {"role": "user", "content": "Run tests and fix any wrong constant in math.py."},
        {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [
            {"id": "c3", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd":"pytest"}'}}]},
        {"role": "tool", "tool_call_id": "c3", "content": "FAIL math.py: VAL = 13 should be VAL = 42"},
    ], chk_call("edit_file", lambda a: "math.py" in a.get("path", "") and "42" in a.get("replacement", "")))
    add("mt_list_then_read", [
        {"role": "user", "content": "List src and then read its Python file."},
        {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [
            {"id": "c4", "type": "function", "function": {"name": "list_dir", "arguments": '{"path":"src"}'}}]},
        {"role": "tool", "tool_call_id": "c4", "content": "[\"README.md\", \"app.py\"]"},
    ], chk_call("read_file", lambda a: "app.py" in a.get("path", "")))
    add("mt_grep_answer", [
        {"role": "user", "content": "Search for TIMEOUT_SEC and tell me its value."},
        {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [
            {"id": "c5", "type": "function", "function": {"name": "grep_search", "arguments": '{"pattern":"TIMEOUT_SEC"}'}}]},
        {"role": "tool", "tool_call_id": "c5", "content": "cfg.py:4: TIMEOUT_SEC = 75"},
    ], lambda r: (r["choices"][0]["finish_reason"] == "stop" and "75" in (r["choices"][0]["message"].get("content") or ""), "final 75"))
    add("mt_followup_prefix", [
        {"role": "user", "content": "Read server.json to find the port number."},
        {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"server.json"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"port": 19443}'},
        {"role": "assistant", "reasoning_content": "", "content": "The port is 19443."},
        {"role": "user", "content": "Is that port above 1024? Answer yes or no."},
    ], lambda r: (r["choices"][0]["finish_reason"] == "stop" and "yes" in (r["choices"][0]["message"].get("content") or "").lower(), "followup yes"))

    # 25-27: Parallel multi-tool calls in one turn
    def chk_par2(exp_fn, kw1, kw2):
        def _f(r):
            c = r["choices"][0]
            calls = parse_calls(c["message"])
            blob = json.dumps(calls)
            ok = (c.get("finish_reason") == "tool_calls" and len(calls) >= 2 and
                  all(nm == exp_fn for nm, _ in calls) and kw1 in blob and kw2 in blob)
            return ok, f"n_calls={len(calls)}"
        return _f

    add("par_two_reads", [{"role": "user", "content": "In this single turn, call read_file in parallel on BOTH alpha.txt and beta.txt."}],
        chk_par2("read_file", "alpha.txt", "beta.txt"), max_tokens=320)
    add("par_git_status_diff", [{"role": "user", "content": "Call BOTH git_status (repo='.') and git_diff (target='HEAD') together in parallel in one turn."}],
        lambda r: (r["choices"][0]["finish_reason"] == "tool_calls" and len(parse_calls(r["choices"][0]["message"])) >= 2,
                   f"n={len(parse_calls(r['choices'][0]['message']))}"), max_tokens=320)
    add("par_two_listdir", [{"role": "user", "content": "In one turn, call list_dir in parallel for both 'src' and 'docs'."}],
        chk_par2("list_dir", "src", "docs"), max_tokens=320)

    # 28-31: Abstain / direct answer across reasoning_effort off/low/high
    add("abstain_off_math", [{"role": "user", "content": "What is 17 + 25? Answer with just the number, do not call any tool."}],
        lambda r: (r["choices"][0]["finish_reason"] == "stop" and "42" in (r["choices"][0]["message"].get("content") or "") and not r["choices"][0]["message"].get("tool_calls"), "42"),
        effort="off")
    add("abstain_low_mutex", [{"role": "user", "content": "In one short sentence, what does a mutex prevent? Answer directly without calling tools."}],
        lambda r: (r["choices"][0]["finish_reason"] == "stop" and len(r["choices"][0]["message"].get("content") or "") > 10 and not r["choices"][0]["message"].get("tool_calls"), "mutex"),
        effort="low")
    add("abstain_high_http404", [{"role": "user", "content": "Which HTTP status code means Not Found? Do not call tools."}],
        lambda r: (r["choices"][0]["finish_reason"] == "stop" and "404" in (r["choices"][0]["message"].get("content") or "") and bool(r["choices"][0]["message"].get("reasoning_content")) and not r["choices"][0]["message"].get("tool_calls"), "404+reason"),
        effort="high", max_tokens=384)
    add("abstain_off_tokyo", [{"role": "user", "content": "What is the capital of Japan? Do not call any tools."}],
        lambda r: (r["choices"][0]["finish_reason"] == "stop" and "Tokyo" in (r["choices"][0]["message"].get("content") or "") and not r["choices"][0]["message"].get("tool_calls"), "Tokyo"),
        effort="off")

    # 32-33: Streaming SSE cases
    def chk_sse_tool(r):
        if not r.get("stream") or not r.get("done"):
            return False, "missing done"
        tcs = []
        fin = None
        usage = None
        for f in r["frames"]:
            if f.get("usage"):
                usage = f["usage"]
            for ch in f.get("choices", []):
                d = ch.get("delta", {})
                if d.get("tool_calls"):
                    tcs.extend(d["tool_calls"])
                if ch.get("finish_reason"):
                    fin = ch["finish_reason"]
        ok = (fin == "tool_calls" and usage is not None and len(tcs) >= 1 and
              tcs[0]["function"]["name"] == "read_file" and
              "Cargo.toml" in tcs[0]["function"]["arguments"])
        return ok, f"sse tool fin={fin}"

    def chk_sse_utf8(r):
        if not r.get("stream") or not r.get("done"):
            return False, "missing done"
        txt = "".join(
            ch.get("delta", {}).get("content", "")
            for f in r["frames"] for ch in f.get("choices", [])
        )
        ok = ("Café" in txt) or ("日本語" in txt) or ("🚀" in txt)
        return ok, f"utf8 len={len(txt)}"

    add("sse_tool_cargo", [{"role": "user", "content": "Read Cargo.toml using read_file."}],
        chk_sse_tool, stream=True)
    add("sse_utf8_echo", [{"role": "user", "content": "Echo back this exact text with no tools: Café — 日本語 🚀"}],
        chk_sse_utf8, tools=None, effort="off", stream=True)

    assert len(cases) == 33, f"Expected 33 cases, got {len(cases)}"
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}"
    h = wait_health(base)
    print(f"BENCH_START host={args.host}:{args.port} model_health={h}")
    m0 = get_json(base, "/metrics")
    cases = build_cases()
    passed = 0
    tot_toks = 0
    tot_ms = 0.0
    ttfts = []
    for cid, name, payload, chk in cases:
        ok, detail, comp, ms, ttft, tps = run_case(args.host, args.port, args.timeout, cid, name, payload, chk)
        if ok:
            passed += 1
        tot_toks += comp
        tot_ms += ms
        ttfts.append(ttft)
        print(f"CASE {cid:02d}/33 {name:<22} {'PASS' if ok else 'FAIL'} tok={comp:3d} ms={ms:7.1f} detail={detail}")
    m1 = get_json(base, "/metrics")
    avg_ttft = sum(ttfts) / len(ttfts)
    eff_tps = (tot_toks * 1000.0 / tot_ms) if tot_ms > 0 else 0.0
    hits = m1.get("prefix_cache_hits", 0) - m0.get("prefix_cache_hits", 0)
    saved = m1.get("prefix_cache_saved_tokens", 0) - m0.get("prefix_cache_saved_tokens", 0)
    print(
        f"BENCH_SUMMARY passed={passed}/33 tokens={tot_toks} wall_ms={tot_ms:.1f} "
        f"eff_tok_s={eff_tps:.2f} avg_ttft_ms={avg_ttft:.1f} "
        f"prefix_hits={hits} prefix_saved_toks={saved}"
    )
    sys.exit(0 if passed >= 30 else 1)


if __name__ == "__main__":
    main()
