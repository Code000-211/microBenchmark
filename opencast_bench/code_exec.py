"""Opt-in isolated evaluator for executable Python, SQL (SQLite) and regex tasks.

NEVER called unless explicitly enabled (--allow-exec or OPENCAST_BENCH_EXEC=1).
All Python execution runs in a fresh isolated subprocess (`-I`), empty temp cwd,
strict wall-clock timeout, CPU/memory rlimits, and a static import/builtin check.
"""
import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile

EXEC_TIMEOUT_S = 3.0
MAX_CODE_BYTES = 16_384
MAX_REGEX_LEN = 512

BLOCKED_MODULES = frozenset({
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "ftplib",
    "ctypes", "multiprocessing", "threading", "signal", "pathlib", "io", "glob",
    "tempfile", "pickle", "marshal", "importlib", "builtins", "codecs", "pty",
    "resource", "fcntl", "termios", "webbrowser", "asyncio", "concurrent",
})

BLOCKED_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
})

BLOCKED_SQL_RE = re.compile(
    r"\b(ATTACH|DETACH|PRAGMA|LOAD_EXTENSION|VACUUM|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE)\b"
    r"|^\s*REPLACE\b|\bOR\s+REPLACE\b",
    re.IGNORECASE | re.MULTILINE,
)


def _strip_sql_literals_and_comments(query: str) -> str:
    """Strip single-quoted string literals and SQL comments before safety keyword checks."""
    out = re.sub(r"'(?:''|[^'])*'", "''", query)
    out = re.sub(r"--[^\n]*", "", out)
    out = re.sub(r"/\*.*?\*/", "", out, flags=re.DOTALL)
    return out


def extract_code_block(text: str, languages=("python", "py", "sql", "regex", "")) -> tuple[str, bool]:
    """Return (code, was_strict). Strips a single fenced code block if present.

    When multiple fenced blocks appear in chatter, prefer the last matching block
    (models often quote the buggy snippet first and put the final fix last).
    """
    stripped = text.strip()
    m = re.match(r"^```([a-zA-Z0-9_+-]*)\s*\n(.*?)\n```\s*$", stripped, re.DOTALL)
    if m:
        lang = m.group(1).lower()
        if lang in languages or not languages:
            return m.group(2).strip(), False
    matches = list(re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)\n```", stripped, re.DOTALL))
    if matches:
        preferred = [x for x in matches if not languages or x.group(1).lower() in languages]
        chosen = preferred[-1] if preferred else matches[-1]
        return chosen.group(2).strip(), False
    return stripped, True


def check_python_ast(code: str, extra_blocked_modules=(), extra_blocked_calls=()) -> str | None:
    """Reject dangerous imports, dunder attribute escapes, and exec/eval builtins."""
    if not code or len(code.encode("utf-8")) > MAX_CODE_BYTES:
        return "empty or oversized code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg}"
    b_mods = BLOCKED_MODULES | frozenset(extra_blocked_modules or ())
    b_calls = BLOCKED_CALLS | frozenset(extra_blocked_calls or ())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in b_mods:
                    return f"blocked import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in b_mods:
                return f"blocked import: {root}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in b_calls:
                return f"blocked builtin: {node.func.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return f"blocked dunder attribute: {node.attr}"
    return None


def _run_python_worker(code: str, func_name: str, tests: list, timeout: float = EXEC_TIMEOUT_S) -> dict:
    harness = r'''
import json, sys, math
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass
payload = json.loads(sys.stdin.read())
ns = {}
exec(compile(payload["code"], "<candidate>", "exec"), ns)
fn = ns.get(payload["func"])
if not callable(fn):
    print(json.dumps({"ok": False, "passed": 0, "total": len(payload["tests"]), "error": f"missing function {payload['func']}"}))
    sys.exit(0)
passed = 0
errors = []
for idx, tc in enumerate(payload["tests"]):
    args = tc["args"]
    expected = tc["expected"]
    try:
        got = fn(*args)
        if isinstance(expected, float):
            ok = isinstance(got, (int, float)) and not isinstance(got, bool) and math.isclose(got, expected, rel_tol=1e-6, abs_tol=1e-6)
        else:
            ok = (got == expected) and (type(got) is type(expected) or (isinstance(got, (list, tuple)) and isinstance(expected, list) and list(got) == expected))
        if ok:
            passed += 1
        else:
            errors.append(f"case {idx}: got {got!r}, expected {expected!r}")
    except Exception as exc:
        errors.append(f"case {idx}: {type(exc).__name__}: {exc}")
print(json.dumps({"ok": passed == len(payload["tests"]), "passed": passed, "total": len(payload["tests"]), "error": "; ".join(errors[:2])}))
'''
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                input=json.dumps({"code": code, "func": func_name, "tests": tests}),
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": len(tests), "error": "timeout"}
        if proc.returncode != 0:
            err = (proc.stderr or "nonzero exit").strip().splitlines()[-1][:200]
            return {"ok": False, "passed": 0, "total": len(tests), "error": err}
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"ok": False, "passed": 0, "total": len(tests), "error": "malformed runner output"}


def _eval_sql(spec: dict, query: str) -> dict:
    q = query.strip().rstrip(";").strip()
    if not q or not re.match(r"^(SELECT|WITH)\b", q, re.IGNORECASE):
        return {"ok": False, "passed": 0, "total": len(spec["datasets"]), "error": "must be a SELECT/WITH query"}
    q_safe = _strip_sql_literals_and_comments(q)
    if ";" in q_safe or BLOCKED_SQL_RE.search(q_safe):
        return {"ok": False, "passed": 0, "total": len(spec["datasets"]), "error": "disallowed SQL statement"}
    passed = 0
    errors = []
    ordered = bool(spec.get("ordered", False))
    for idx, ds in enumerate(spec["datasets"]):
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(spec["schema"])
            for stmt in ds["inserts"]:
                conn.execute(stmt)
            cur = conn.execute(q)
            got = [list(r) for r in cur.fetchall()]
            exp = ds["expected"]
            ok = got == exp if ordered else sorted(got, key=repr) == sorted(exp, key=repr)
            if ok:
                passed += 1
            else:
                errors.append(f"dataset {idx}: got {got[:3]!r}, expected {exp[:3]!r}")
        except sqlite3.Error as exc:
            errors.append(f"dataset {idx}: {exc}")
        finally:
            conn.close()
    total = len(spec["datasets"])
    return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errors[:2])}


def _eval_regex(spec: dict, pattern: str) -> dict:
    if not pattern or len(pattern) > MAX_REGEX_LEN:
        return {"ok": False, "passed": 0, "total": len(spec["positives"]) + len(spec["negatives"]), "error": "invalid regex length"}
    harness = r'''
import json, re, sys
payload = json.loads(sys.stdin.read())
try:
    rx = re.compile(payload["pattern"])
except re.error as exc:
    print(json.dumps({"ok": False, "passed": 0, "total": payload["total"], "error": f"re.error: {exc}"}))
    sys.exit(0)
mode = payload["mode"]
fn = rx.fullmatch if mode == "fullmatch" else rx.search
passed = 0
errors = []
for s in payload["positives"]:
    if fn(s) is not None:
        passed += 1
    else:
        errors.append(f"missed positive {s!r}")
for s in payload["negatives"]:
    if fn(s) is None:
        passed += 1
    else:
        errors.append(f"matched negative {s!r}")
print(json.dumps({"ok": passed == payload["total"], "passed": passed, "total": payload["total"], "error": "; ".join(errors[:2])}))
'''
    total = len(spec["positives"]) + len(spec["negatives"])
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                input=json.dumps({
                    "pattern": pattern,
                    "mode": spec.get("mode", "fullmatch"),
                    "positives": spec["positives"],
                    "negatives": spec["negatives"],
                    "total": total,
                }),
                capture_output=True,
                text=True,
                timeout=2.0,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "regex timeout"}
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"ok": False, "passed": 0, "total": total, "error": "malformed regex output"}


def _eval_repo(spec: dict, raw_text: str, timeout: float = 4.0) -> dict:
    """Apply JSON file patches to a mini Python repo and run multi-file tests in isolated python -I."""
    body, _ = extract_code_block(raw_text, languages=("json", ""))
    try:
        patches = json.loads(body)
    except ValueError as exc:
        return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": f"invalid JSON patch: {exc}"}
    if not isinstance(patches, dict) or not patches:
        return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": "patch must be a non-empty JSON object {filename: source}"}
    repo_files = spec["files"]
    readonly = set(spec.get("readonly") or ())
    merged = dict(repo_files)
    for fname, content in patches.items():
        if not isinstance(fname, str) or not isinstance(content, str):
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": "patch keys and values must be strings"}
        norm = fname.replace("\\", "/").lstrip("./")
        if norm.startswith("/") or ".." in norm.split("/") or not norm.endswith(".py"):
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": f"invalid patch path: {fname}"}
        if norm not in repo_files or norm in readonly:
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": f"cannot patch file: {norm}"}
        ast_err = check_python_ast(content)
        if ast_err:
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": f"{norm}: {ast_err}"}
        merged[norm] = content

    with tempfile.TemporaryDirectory() as tmp:
        for rel, src in merged.items():
            dest = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(src)
        harness = (
            "import sys\n"
            "try:\n"
            "    import resource\n"
            "    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))\n"
            "    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))\n"
            "except Exception:\n"
            "    pass\n"
            f"sys.path.insert(0, {tmp!r})\n"
            + spec["tests_code"]
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": "repo test timeout"}
        if proc.returncode != 0:
            err = (proc.stderr or "nonzero exit").strip().splitlines()[-1][:220]
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": err}
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": "malformed repo runner output"}


def evaluate_code(case: dict, text: str) -> dict:
    """Evaluate a code_exec / sql_exec / regex_exec / repo_exec case. Returns {ok, format_ok, content_ok, passed, total, error}."""
    kind = case["kind"]
    spec = case["spec"]
    if kind == "repo_exec":
        _, strict = extract_code_block(text, languages=("json", ""))
        res = _eval_repo(spec, text)
        return {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")}
    code, strict = extract_code_block(text)
    if kind == "code_exec":
        err = check_python_ast(
            code,
            extra_blocked_modules=spec.get("forbidden_modules", ()),
            extra_blocked_calls=spec.get("forbidden_calls", ()),
        )
        if err:
            return {"ok": False, "format_ok": strict, "content_ok": False, "passed": 0, "total": len(spec["tests"]), "error": err}
        res = _run_python_worker(code, spec["func"], spec["tests"])
        return {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")}
    if kind == "sql_exec":
        res = _eval_sql(spec, code)
        return {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")}
    if kind == "regex_exec":
        res = _eval_regex(spec, code)
        return {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")}
    raise ValueError(f"unsupported executable kind: {kind}")
