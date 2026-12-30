"""Opt-in isolated evaluator for executable Python, SQL (SQLite) and regex tasks.

NEVER called unless explicitly enabled (--allow-exec or OPENCAST_BENCH_EXEC=1).
All Python execution runs in a fresh isolated subprocess (`-I`), empty temp cwd,
strict wall-clock timeout, CPU/memory rlimits, and a static import/builtin check.
"""
import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile

EXEC_TIMEOUT_S = 3.0
MAX_CODE_BYTES = 524_288
MAX_SQL_BYTES = 32_768
MAX_REGEX_LEN = 512

ALLOWED_PYTHON_MODULES = frozenset({
    "math", "cmath", "fractions", "decimal", "statistics", "random",
    "collections", "heapq", "bisect", "array", "itertools", "functools",
    "re", "string", "json", "copy", "dataclasses", "typing", "enum", "abc",
    "numbers", "time", "datetime", "struct", "zlib", "hashlib", "base64",
    "uuid", "queue", "graphlib", "unicodedata", "textwrap", "difflib",
    "pprint", "contextlib", "typing_extensions", "__future__",
})

BLOCKED_MODULES = frozenset({
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "ftplib",
    "ctypes", "multiprocessing", "threading", "signal", "pathlib", "io", "glob",
    "tempfile", "pickle", "marshal", "importlib", "builtins", "codecs", "pty",
    "resource", "fcntl", "termios", "webbrowser", "asyncio", "concurrent",
    "inspect", "gc", "traceback", "types", "linecache", "pdb", "bdb",
    "code", "codeop", "runpy", "pkgutil", "zipimport", "faulthandler",
    "tracemalloc", "dis", "operator", "posix", "_io", "_posixsubprocess", "sqlite3",
})

BLOCKED_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
})

BLOCKED_FRAME_ATTRS = frozenset({
    "f_back", "f_globals", "f_locals", "f_builtins", "f_code",
    "gi_frame", "cr_frame", "ag_frame", "tb_frame", "tb_next",
})

BLOCKED_SANDBOX_ATTRS = frozenset({
    "os", "sys", "io", "_io", "builtins", "subprocess", "posix", "nt",
    "ctypes", "importlib", "shutil", "socket", "signal", "inspect", "gc",
    "pathlib", "tempfile", "_posixsubprocess", "_exit", "settrace", "setprofile",
    "modules", "_os", "_sys", "bltns", "_types", "_thread", "platform",
    "_getframe", "_current_frames", "Formatter", "get_field", "get_value", "vformat",
})

BLOCKED_REFLECT_STRINGS = (
    "__globals__", "__builtins__", "__subclasses__", "__closure__",
    "tb_frame", "f_back", "f_locals", "f_globals", "f_builtins",
)

_PY_AUDIT_HOOK_CODE = r'''
    _mb_blocked_ev = frozenset({
        "sys._getframe", "sys._current_frames", "sys.settrace", "sys.setprofile",
        "sys.addaudithook", "subprocess.Popen", "os.system", "os.posix_spawn",
        "os.fork", "os.exec", "os.remove", "os.unlink", "os.rmdir", "os.rename",
        "os.chmod", "os.chown", "os.mkdir", "os.makedirs",
        "os.putenv", "os.unsetenv", "os.truncate", "os.symlink", "os.link", "os.chroot",
        "os.chdir", "os.kill", "socket.connect", "socket.bind", "socket.getaddrinfo",
        "ctypes.dlopen", "ctypes.dlsym", "shutil.rmtree", "shutil.move", "shutil.copyfile",
        "gc.get_objects", "gc.get_referrers", "gc.get_referents",
    })
    _mb_rp = _mb_os.path.realpath
    _mb_sep = _mb_os.sep
    _mb_roots = tuple(
        _mb_rp(p)
        for p in (_mb_sys.prefix, _mb_sys.base_prefix, _mb_os.path.dirname(_mb_os.__file__), _mb_tmp_dir)
        if p
    )
    def _mb_in_roots(p_obj):
        if not isinstance(p_obj, (str, bytes)):
            return False
        p_str = p_obj.decode("utf-8", "replace") if isinstance(p_obj, bytes) else p_obj
        rp = _mb_rp(p_str)
        return any(rp == r or rp.startswith(r + _mb_sep) for r in _mb_roots)
    def _mb_audit(event, args):
        if event in _mb_blocked_ev:
            raise PermissionError(f"sandbox blocked: {event}")
        if event in ("os.listdir", "os.scandir"):
            if not args or not _mb_in_roots(args[0]):
                raise PermissionError(f"sandbox blocked: {event}")
        elif event == "open":
            path, mode, flags = args
            if isinstance(mode, str) and any(c in mode for c in "wax+"):
                raise PermissionError("sandbox blocked: write open")
            if isinstance(flags, int) and (flags & 0x3) != 0:
                raise PermissionError("sandbox blocked: write flags")
            if isinstance(path, (str, bytes)) and not _mb_in_roots(path):
                raise PermissionError(f"sandbox blocked: open {path}")
    _mb_sys.addaudithook(_mb_audit)
    for _mb_m in (_mb_os, _mb_sys.modules.get("posix"), _mb_sys.modules.get("nt")):
        if _mb_m is None:
            continue
        for _mb_fn in (
            "_exit", "system", "popen", "fork", "execv", "execl", "execve", "execvp",
            "execlp", "execle", "execvpe", "spawnv", "spawnl", "posix_spawn", "posix_spawnp",
        ):
            if hasattr(_mb_m, _mb_fn):
                try:
                    delattr(_mb_m, _mb_fn)
                except Exception:
                    pass
'''

# Standard OOP/protocol dunders that are safe in normal Python classes and cannot escape the sandbox.
SAFE_DUNDERS = frozenset({
    "__init__", "__new__", "__post_init__", "__slots__", "__name__", "__len__", "__bool__",
    "__iter__", "__next__", "__repr__", "__str__", "__hash__", "__call__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__getitem__", "__setitem__", "__delitem__", "__contains__",
    "__enter__", "__exit__",
    "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__",
    "__radd__", "__rsub__", "__rmul__", "__neg__", "__pos__", "__abs__",
})


def _run_py_isolated(cmd, *, timeout, cwd, env=None, input=None):
    """Run subprocess in its own process group and SIGKILL the group on timeout."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            pass
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)

BLOCKED_SQL_RE = re.compile(
    r"\b(ATTACH|DETACH|PRAGMA|LOAD_EXTENSION|VACUUM|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE)\b"
    r"|\A\s*REPLACE\b|\bOR\s+REPLACE\b",
    re.IGNORECASE | re.MULTILINE,
)


_SQL_LEX_RE = re.compile(r"'(?:''|[^'])*'|--[^\n]*|/\*.*?\*/", re.DOTALL)


def _strip_sql_literals_and_comments(query: str) -> str:
    """Single-pass lexer stripping SQL string literals and comments before safety keyword checks."""
    return _SQL_LEX_RE.sub(lambda m: "''" if m.group(0).startswith("'") else " ", query)


def _extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Find fenced code blocks in O(n) without regex backtracking."""
    blocks = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("```", pos)
        if start < 0:
            break
        nl = text.find("\n", start + 3)
        if nl < 0:
            break
        lang = text[start + 3:nl].strip()
        if not re.fullmatch(r"[a-zA-Z0-9_+-]*", lang):
            pos = start + 3
            continue
        search = nl
        end = -1
        while True:
            cand = text.find("\n```", search)
            if cand < 0:
                break
            after = cand + 4
            eol = text.find("\n", after)
            tail = text[after:] if eol < 0 else text[after:eol]
            if not tail.strip(" \t\r"):
                end = cand
                break
            search = after
        if end < 0:
            break
        blocks.append((lang.lower(), text[nl + 1:end].strip()))
        pos = end + 4
    return blocks


def extract_code_block(text: str, languages=("python", "py", "sql", "regex", "")) -> tuple[str, bool]:
    """Return (code, was_strict). Strips a single fenced code block if present.

    When multiple fenced blocks appear in chatter, prefer the last matching block
    (models often quote the buggy snippet first and put the final fix last).
    """
    stripped = text.strip()
    blocks = _extract_fenced_blocks(stripped)
    if blocks:
        preferred = [body for lang, body in blocks if not languages or lang in languages]
        chosen = preferred[-1] if preferred else blocks[-1][1]
        return chosen, False
    return stripped, True


def check_python_ast(code: str, extra_blocked_modules=(), extra_blocked_calls=(), extra_allowed_modules=()) -> str | None:
    """Reject dangerous imports (strict stdlib allowlist), dunder/frame escapes, and exec/eval builtins."""
    if not code:
        return "empty code"
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        return f"oversized code (>{MAX_CODE_BYTES} bytes)"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg}"
    b_mods = BLOCKED_MODULES | frozenset(extra_blocked_modules or ())
    a_mods = (ALLOWED_PYTHON_MODULES | frozenset(extra_allowed_modules or ())) - b_mods
    b_calls = BLOCKED_CALLS | frozenset(extra_blocked_calls or ())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in b_mods or root not in a_mods:
                    return f"blocked import: {root}"
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in b_mods or alias.name in BLOCKED_SANDBOX_ATTRS:
                    return f"blocked import: {alias.name}"
            if node.level and node.level > 0:
                continue  # relative import within repo package
            root = (node.module or "").split(".", 1)[0]
            if root in b_mods or root not in a_mods:
                return f"blocked import: {root}"
        elif isinstance(node, ast.Name):
            if node.id in b_calls:
                return f"blocked builtin: {node.id}"
            if node.id.startswith("__") and node.id.endswith("__") and node.id not in ("__name__", "__doc__", "__slots__"):
                return f"blocked dunder name: {node.id}"
        elif isinstance(node, ast.MatchClass):
            for attr in node.kwd_attrs:
                if attr in BLOCKED_FRAME_ATTRS or attr in BLOCKED_SANDBOX_ATTRS:
                    return f"blocked match attribute: {attr}"
                if attr.startswith("__") and attr.endswith("__") and attr not in SAFE_DUNDERS:
                    return f"blocked match dunder attribute: {attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for tok in BLOCKED_REFLECT_STRINGS:
                if tok in node.value:
                    return f"blocked reflection string: {tok}"
        elif isinstance(node, ast.Attribute) and (node.attr in BLOCKED_FRAME_ATTRS or node.attr in BLOCKED_SANDBOX_ATTRS):
            return f"blocked attribute: {node.attr}"
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("__")
            and node.attr.endswith("__")
            and node.attr not in SAFE_DUNDERS
        ):
            return f"blocked dunder attribute: {node.attr}"
    return None


def _run_python_worker(code: str, func_name: str, tests: list, timeout: float = EXEC_TIMEOUT_S) -> dict:
    import secrets
    nonce = secrets.token_hex(12)
    harness = (
        "def _mb_main():\n"
        "    import json as _mb_json, os as _mb_os, sys as _mb_sys, math as _mb_math\n"
        "    _mb_nonce = _mb_os.environ.pop('MB_VERDICT_NONCE', '')\n"
        "    _mb_exit = _mb_os._exit\n"
        "    _mb_tmp_dir = ''\n"
        "    _mb_dumps = _mb_json.dumps\n"
        "    _mb_write = _mb_sys.stdout.write\n"
        "    _mb_flush = _mb_sys.stdout.flush\n"
        "    def _mb_emit(obj):\n"
        "        d = dict(obj)\n"
        "        d['nonce'] = _mb_nonce\n"
        "        _mb_write(_mb_dumps(d) + '\\n')\n"
        "        _mb_flush()\n"
        "        _mb_exit(0)\n"
        "    try:\n"
        "        import resource\n"
        "        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))\n"
        "        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))\n"
        "    except Exception:\n"
        "        pass\n"
        "    payload = _mb_json.loads(_mb_sys.stdin.read())\n"
        + _PY_AUDIT_HOOK_CODE
        + "    del _mb_os\n"
        "    ns = {}\n"
        "    try:\n"
        "        exec(compile(payload['code'], '<candidate>', 'exec'), ns)\n"
        "    except BaseException as exc:\n"
        "        _mb_emit({'ok': False, 'passed': 0, 'total': len(payload['tests']), 'error': f'load error: {type(exc).__name__}: {exc}'})\n"
        "        _mb_sys.exit(0)\n"
        "    fn = ns.get(payload['func'])\n"
        "    if not callable(fn):\n"
        "        _mb_emit({'ok': False, 'passed': 0, 'total': len(payload['tests']), 'error': f\"missing function {payload['func']}\"})\n"
        "        _mb_sys.exit(0)\n"
        "    passed = 0\n"
        "    errors = []\n"
        "    for idx, tc in enumerate(payload['tests']):\n"
        "        args = tc['args']\n"
        "        expected = tc['expected']\n"
        "        try:\n"
        "            got = fn(*args)\n"
        "            if isinstance(expected, float):\n"
        "                ok = isinstance(got, (int, float)) and not isinstance(got, bool) and _mb_math.isclose(got, expected, rel_tol=1e-6, abs_tol=1e-6)\n"
        "            else:\n"
        "                ok = (got == expected) and (type(got) is type(expected) or (isinstance(got, (list, tuple)) and isinstance(expected, list) and list(got) == expected))\n"
        "            if ok:\n"
        "                passed += 1\n"
        "            else:\n"
        "                errors.append(f'case {idx}: got {got!r}, expected {expected!r}')\n"
        "        except BaseException as exc:\n"
        "            errors.append(f'case {idx}: {type(exc).__name__}: {exc}')\n"
        "    _mb_emit({'ok': passed == len(payload['tests']), 'passed': passed, 'total': len(payload['tests']), 'error': '; '.join(errors[:2])})\n"
        "_mb_main()\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = _run_py_isolated(
                [sys.executable, "-I", "-c", harness],
                input=json.dumps({"code": code, "func": func_name, "tests": tests}),
                timeout=timeout,
                cwd=tmp,
                env={
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "MB_VERDICT_NONCE": nonce,
                },
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": len(tests), "error": "timeout"}
        if proc.returncode != 0:
            err = (proc.stderr or "nonzero exit").strip().splitlines()[-1][:200]
            return {"ok": False, "passed": 0, "total": len(tests), "error": err}
        for line in reversed((proc.stdout or "").splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    if obj.get("nonce") == nonce:
                        return {k: v for k, v in obj.items() if k != "nonce"}
                except ValueError:
                    pass
        return {"ok": False, "passed": 0, "total": len(tests), "error": "malformed runner output"}


def _eval_sql(spec: dict, query: str, timeout: float = EXEC_TIMEOUT_S) -> dict:
    q = query.strip().rstrip(";").strip()
    total = len(spec["datasets"])
    if not q or len(q.encode("utf-8")) > MAX_SQL_BYTES:
        return {"ok": False, "passed": 0, "total": total, "error": "empty or oversized SQL"}
    q_safe = _strip_sql_literals_and_comments(q)
    if not re.match(r"^(SELECT|WITH)\b", q_safe.lstrip(), re.IGNORECASE):
        return {"ok": False, "passed": 0, "total": total, "error": "must be a SELECT/WITH query"}
    if ";" in q_safe or BLOCKED_SQL_RE.search(q_safe):
        return {"ok": False, "passed": 0, "total": total, "error": "disallowed SQL statement"}
    harness = r'''
import json, sqlite3, sys, time
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass
payload = json.loads(sys.stdin.read())
spec = payload["spec"]
q = payload["query"]
ordered = bool(spec.get("ordered", False))
deadline = time.monotonic() + float(payload["timeout"])
passed = 0
errors = []
for idx, ds in enumerate(spec["datasets"]):
    conn = sqlite3.connect(":memory:")
    try:
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
        conn.executescript(spec["schema"])
        for stmt in ds["inserts"]:
            conn.execute(stmt)
        exp = ds["expected"]
        if time.monotonic() > deadline:
            errors.append(f"dataset {idx}: sql timeout")
            break
        cur = conn.execute(q)
        max_rows = len(exp) + 1
        got = [list(r) for r in cur.fetchmany(max_rows)]
        if len(got) > len(exp):
            errors.append(f"dataset {idx}: too many rows (>{len(exp)})")
            continue
        ok = got == exp if ordered else sorted(got, key=repr) == sorted(exp, key=repr)
        if ok:
            passed += 1
        else:
            errors.append(f"dataset {idx}: got {got[:3]!r}, expected {exp[:3]!r}")
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            errors.append(f"dataset {idx}: sql timeout")
            break
        errors.append(f"dataset {idx}: {exc}")
    except sqlite3.Error as exc:
        errors.append(f"dataset {idx}: {exc}")
    finally:
        conn.close()
total = len(spec["datasets"])
print(json.dumps({"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errors[:2])}))
'''
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = _run_py_isolated(
                [sys.executable, "-I", "-c", harness],
                input=json.dumps({"spec": spec, "query": q, "timeout": timeout}),
                timeout=timeout + 1.0,
                cwd=tmp,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "sql timeout"}
        if proc.returncode != 0:
            err = (proc.stderr or "nonzero exit").strip().splitlines()[-1][:200]
            return {"ok": False, "passed": 0, "total": total, "error": err}
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"ok": False, "passed": 0, "total": total, "error": "malformed sql output"}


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
            proc = _run_py_isolated(
                [sys.executable, "-I", "-c", harness],
                input=json.dumps({
                    "pattern": pattern,
                    "mode": spec.get("mode", "fullmatch"),
                    "positives": spec["positives"],
                    "negatives": spec["negatives"],
                    "total": total,
                }),
                timeout=2.0,
                cwd=tmp,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"},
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
    local_mods = {
        p.replace("\\", "/").split("/", 1)[0].removesuffix(".py")
        for p in repo_files
    }
    merged = dict(repo_files)
    for fname, content in patches.items():
        if not isinstance(fname, str) or not isinstance(content, str):
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": "patch keys and values must be strings"}
        norm = fname.replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if not norm or norm.startswith("/") or ".." in norm.split("/") or not norm.endswith(".py"):
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": f"invalid patch path: {fname}"}
        if norm not in repo_files or norm in readonly:
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": f"cannot patch file: {norm}"}
        ast_err = check_python_ast(content, extra_allowed_modules=local_mods)
        if ast_err:
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": f"{norm}: {ast_err}"}
        merged[norm] = content

    import secrets
    raw_tests = spec["tests_code"]
    nonce = secrets.token_hex(12) if "print(json.dumps(" in raw_tests else None
    patched_tests = raw_tests.replace("print(json.dumps(", "_mb_print(_mb_auth(") if nonce else raw_tests

    with tempfile.TemporaryDirectory() as tmp:
        for rel, src in merged.items():
            dest = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(src)
        harness = (
            "def _mb_main():\n"
            "    import json as _mb_json, os as _mb_os, sys as _mb_sys\n"
            "    _mb_nonce = _mb_os.environ.pop('MB_VERDICT_NONCE', '')\n"
            "    _mb_exit = _mb_os._exit\n"
            f"    _mb_tmp_dir = {tmp!r}\n"
            "    _mb_dumps = _mb_json.dumps\n"
            "    _mb_write = _mb_sys.stdout.write\n"
            "    _mb_flush = _mb_sys.stdout.flush\n"
            "    def _mb_auth(obj):\n"
            "        d = dict(obj)\n"
            "        d['nonce'] = _mb_nonce\n"
            "        return _mb_dumps(d)\n"
            "    _mb_emitted = [False]\n"
            "    def _mb_print(s):\n"
            "        _mb_emitted[0] = True\n"
            "        _mb_write(str(s) + '\\n')\n"
            "        _mb_flush()\n"
            "        _mb_exit(0)\n"
            "    try:\n"
            "        import resource\n"
            "        resource.setrlimit(resource.RLIMIT_CPU, (4, 4))\n"
            "        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))\n"
            "    except Exception:\n"
            "        pass\n"
            + _PY_AUDIT_HOOK_CODE
            + "    del _mb_os\n"
            f"    _mb_sys.path.insert(0, {tmp!r})\n"
            "    try:\n"
            f"        exec(compile({patched_tests!r}, '<repo_harness>', 'exec'), {{'__name__': '__main__', '_mb_auth': _mb_auth, '_mb_print': _mb_print}})\n"
            "    except BaseException as _mb_exc:\n"
            "        if not _mb_emitted[0]:\n"
            f"            _mb_print(_mb_auth({{'ok': False, 'passed': 0, 'total': {int(spec.get('total_tests', 1))}, 'error': f'{{type(_mb_exc).__name__}}: {{_mb_exc}}'}}))\n"
            "_mb_main()\n"
        )
        run_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            **({"MB_VERDICT_NONCE": nonce} if nonce else {}),
        }
        try:
            proc = _run_py_isolated(
                [sys.executable, "-I", "-c", harness],
                timeout=timeout,
                cwd=tmp,
                env=run_env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": "repo test timeout"}
        if proc.returncode != 0:
            err = (proc.stderr or "nonzero exit").strip().splitlines()[-1][:220]
            return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": err}
        for line in reversed((proc.stdout or "").splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    if "ok" in obj:
                        if nonce is not None:
                            if obj.get("nonce") != nonce:
                                continue
                            obj = {k: v for k, v in obj.items() if k != "nonce"}
                        return obj
                except ValueError:
                    pass
        return {"ok": False, "passed": 0, "total": spec.get("total_tests", 1), "error": "malformed repo runner output"}


def _forward_exec_extras(res: dict, out: dict) -> dict:
    for k in ("score", "metric_name", "metric_value", "speedup", "baseline_ms", "candidate_ms", "max_err", "metric", "target"):
        if k in res:
            out[k] = res[k]
    return out


def evaluate_code(case: dict, text: str) -> dict:
    """Evaluate a code_exec / sql_exec / regex_exec / repo_exec / polyglot case.

    Returns {ok, format_ok, content_ok, passed, total, error, [score], ...}.
    """
    kind = case["kind"]
    spec = case["spec"]
    if kind == "repo_exec":
        _, strict = extract_code_block(text, languages=("json", ""))
        res = _eval_repo(spec, text)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "cpp_exec":
        from .polyglot_exec import eval_cpp
        code, strict = extract_code_block(text, languages=("cpp", "c++", "cc", "cxx", "hpp", "h", ""))
        res = eval_cpp(spec, code)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "rust_exec":
        from .polyglot_exec import eval_rust
        code, strict = extract_code_block(text, languages=("rust", "rs", ""))
        res = eval_rust(spec, code)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "go_exec":
        from .polyglot_exec import eval_go
        code, strict = extract_code_block(text, languages=("go", "golang", ""))
        res = eval_go(spec, code)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "ts_exec":
        from .polyglot_exec import eval_ts
        code, strict = extract_code_block(text, languages=("typescript", "ts", "javascript", "js", ""))
        res = eval_ts(spec, code)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "kernel_bench":
        from .polyglot_exec import eval_kernel_bench
        code, strict = extract_code_block(text, languages=("cpp", "c++", "cc", "cxx", "hpp", "h", ""))
        files = dict(spec.get("files") or {})
        files[spec["solution_file"]] = code
        res = eval_kernel_bench(spec, files)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
               "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "ml_eval":
        from .polyglot_exec import eval_ml_repo
        code, strict = extract_code_block(text, languages=("python", "py", ""))
        files = dict(spec.get("files") or {})
        files[spec["solution_file"]] = code
        res = eval_ml_repo(spec, files)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
               "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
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
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "sql_exec":
        res = _eval_sql(spec, code)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    if kind == "regex_exec":
        res = _eval_regex(spec, code)
        return _forward_exec_extras(res, {"ok": bool(res["ok"]), "format_ok": strict, "content_ok": bool(res["ok"]),
                "passed": res["passed"], "total": res["total"], "error": res.get("error", "")})
    raise ValueError(f"unsupported executable kind: {kind}")
