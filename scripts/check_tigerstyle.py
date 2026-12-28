#!/usr/bin/env python3
"""Mechanical TigerStyle and FTLC --facts auditor for hexlight."""

import argparse
import json
import pathlib
import re
import sys

MAX_COLS = 100
MAX_FN_LINES = 70
MIN_ASSERT_AVG = 2.0

PURE_DIRS = (
    "src/core/", "src/exl3/", "src/qwen4/", "src/sim/",
    "src/safetensors/", "src/dst/", "src/tools/"
)
DSP_DIR = "src/htp/"
NO_SIZE_T_DIRS = PURE_DIRS

BANNED_HEAP_RE = re.compile(
    r"\b(malloc|calloc|realloc|free|new|delete|std::vector|std::string|throw|try|catch)\b"
)
SIZE_T_RE = re.compile(r"\b(std::)?s?size_t\b")
ASSERT_RE = re.compile(r"\b(HL_ASSERT|HTP_ASSERT|static_assert|_Static_assert)\s*\(")


def strip_comments_and_strings(text: str) -> str:
    """Replace comments and string/char literals with spaces preserving line layout."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.extend("  ")
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.extend("  ")
                i += 2
        elif c in ('"', "'"):
            q = c
            out.append(" ")
            i += 1
            while i < n and text[i] != q:
                if text[i] == "\\" and i + 1 < n:
                    out.extend("  ")
                    i += 2
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            if i < n:
                out.append(" ")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_function_spans(clean_lines: list[str]) -> list[tuple[str, int, int]]:
    """Find top/namespace-level function spans (name, start_line_1idx, end_line_1idx)."""
    spans = []
    depth = 0
    in_fn = False
    fn_start = 0
    fn_name = ""
    pending_header = ""

    for idx, line in enumerate(clean_lines, start=1):
        stripped = line.strip()
        if not in_fn:
            if stripped and not stripped.startswith("#"):
                pending_header = (pending_header + " " + stripped).strip()
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "{":
                hdr = pending_header
                is_ns = re.search(r"\b(namespace|struct|class|enum|union|extern)\b", hdr)
                is_fn_hdr = (
                    not in_fn
                    and not is_ns
                    and "(" in hdr
                    and ")" in hdr
                    and "=" not in hdr.split("(")[0]
                )
                depth += 1
                if is_fn_hdr:
                    in_fn = True
                    fn_start = idx
                    m = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", hdr)
                    fn_name = m[-1] if m else "<anon>"
                pending_header = ""
            elif ch == "}":
                depth = max(0, depth - 1)
                if in_fn and (depth == 0 or depth == 1):
                    # Handle both global and namespace hexlight functions.
                    if depth <= 1 and (not re.search(r"^\s*namespace\b", hdr) if False else True):
                        spans.append((fn_name, fn_start, idx))
                        in_fn = False
            elif ch == ";" and not in_fn:
                pending_header = ""
            i += 1
    return spans


def scan_functions(clean_lines: list[str]) -> list[tuple[str, int, int]]:
    """Accurate brace-tracking function length scanner supporting namespaces."""
    spans = []
    scope_stack = []
    in_fn = False
    fn_start = 0
    fn_name = ""
    fn_depth = 0
    hdr = ""

    for idx, line in enumerate(clean_lines, start=1):
        s = line.strip()
        if not in_fn and s and not s.startswith("#"):
            hdr = (hdr + " " + s).strip()
        for ch in line:
            if ch == "{":
                if not in_fn:
                    is_block_decl = bool(
                        re.search(r"\b(namespace|struct|class|enum|union)\b", hdr)
                        or re.match(r'^extern\s*"C"\s*\{?$', hdr.strip())
                    )
                    if is_block_decl:
                        scope_stack.append("block")
                        hdr = ""
                    elif "(" in hdr and ")" in hdr:
                        scope_stack.append("fn")
                        in_fn = True
                        fn_start = idx
                        fn_depth = len(scope_stack)
                        names = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", hdr)
                        fn_name = names[-1] if names else "<fn>"
                        hdr = ""
                    else:
                        scope_stack.append("other")
                        hdr = ""
                else:
                    scope_stack.append("inner")
            elif ch == "}":
                if scope_stack:
                    scope_stack.pop()
                if in_fn and len(scope_stack) < fn_depth:
                    spans.append((fn_name, fn_start, idx))
                    in_fn = False
            elif ch == ";" and not in_fn:
                hdr = ""
    return spans


def check_file(path: pathlib.Path, root: pathlib.Path) -> tuple[list[str], int, int]:
    """Audit one source file; returns (errors, fn_count, assert_count)."""
    rel = path.relative_to(root).as_posix()
    raw = path.read_text(encoding="utf-8")
    raw_lines = raw.splitlines()
    errors = []

    for idx, line in enumerate(raw_lines, start=1):
        if len(line) > MAX_COLS:
            errors.append(f"{rel}:{idx}: line length {len(line)} > {MAX_COLS}")

    clean = strip_comments_and_strings(raw)
    clean_lines = clean.splitlines()

    if rel.startswith(PURE_DIRS) or rel.startswith(DSP_DIR):
        for idx, line in enumerate(clean_lines, start=1):
            m = BANNED_HEAP_RE.search(line)
            if m:
                errors.append(f"{rel}:{idx}: banned construct '{m.group(1)}'")
    if rel.startswith(NO_SIZE_T_DIRS):
        for idx, line in enumerate(clean_lines, start=1):
            m = SIZE_T_RE.search(line)
            if m:
                errors.append(f"{rel}:{idx}: banned '{m.group(0)}' (use u32/u64)")

    spans = scan_functions(clean_lines)
    for name, start, end in spans:
        length = end - start + 1
        if length > MAX_FN_LINES:
            errors.append(f"{rel}:{start}: function '{name}' is {length} lines (> {MAX_FN_LINES})")

    asserts = len(ASSERT_RE.findall(clean))
    return errors, len(spans), asserts


def check_facts(facts_path: pathlib.Path) -> list[str]:
    """Verify FTLC --facts reports zero allocations, exceptions, or syscalls in pure core."""
    data = json.loads(facts_path.read_text(encoding="utf-8"))
    errors = []
    checked = 0
    pure_core_prefixes = ("core/", "exl3/", "qwen4/", "sim/", "safetensors/")
    for fn in data.get("functions", []):
        if fn.get("runtime", False):
            continue
        at = str(fn.get("at", "")).replace("\\", "/")
        if any(p in at for p in pure_core_prefixes):
            checked += 1
            for field in ("allocates", "may_throw", "syscall"):
                val = fn.get(field)
                if val is not None:
                    errors.append(f"FTLC facts {fn.get('name')} ({at}): {field}={val}")
    if checked < 5:
        errors.append(f"FTLC facts checked only {checked} pure-core functions (expected >= 5)")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check TigerStyle & FTLC facts compliance.")
    parser.add_argument("--facts", type=pathlib.Path, default=None, help="Optional FTLC facts.json")
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    files = sorted(
        p for p in (root / "src").rglob("*")
        if p.is_file() and p.suffix in (".hpp", ".cpp", ".c")
    )
    if not files:
        print("TIGERSTYLE_FAIL no source files under src/")
        return 1

    all_errors = []
    total_fns = 0
    total_asserts = 0
    for f in files:
        errs, fn_cnt, as_cnt = check_file(f, root)
        all_errors.extend(errs)
        total_fns += fn_cnt
        total_asserts += as_cnt

    if args.facts is not None:
        all_errors.extend(check_facts(args.facts))

    avg_asserts = (total_asserts / total_fns) if total_fns > 0 else 0.0
    if avg_asserts < MIN_ASSERT_AVG:
        all_errors.append(f"Assertion density {avg_asserts:.2f} < {MIN_ASSERT_AVG:.2f} per fn")

    if all_errors:
        for err in all_errors:
            print(f"TIGERSTYLE_ERR {err}")
        return 1

    print(
        f"TIGERSTYLE_PASS files={len(files)} functions={total_fns} "
        f"assertions={total_asserts} avg_per_fn={avg_asserts:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
