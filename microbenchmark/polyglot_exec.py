"""Isolated compiled & runtime evaluators for C++20, Rust, Go, TypeScript, Kernel-Opt, and ML tasks.

NEVER called unless explicitly enabled (--allow-exec or OPENCAST_BENCH_EXEC=1).
All builds & executions run inside fresh temporary directories with strict
timeouts, static safety checks, stripped environments, and CPU rlimits.
"""
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile

COMPILE_TIMEOUT_S = 25.0
RUN_TIMEOUT_S = 6.0
KERNEL_BENCH_TIMEOUT_S = 18.0
ML_EVAL_TIMEOUT_S = 10.0
MAX_POLYGLOT_BYTES = 131_072

# Shared warm Go build cache in tempdir so `go test -race` takes ~0.5s instead of ~10s.
_GO_CACHE_DIR = os.path.join(tempfile.gettempdir(), "microbenchmark_gocache")

_CPP_BLOCKED_INCLUDE_RE = re.compile(
    r'#\s*include\s*[<"](?:fstream|filesystem|cstdio|stdio\.h|unistd\.h|fcntl\.h|dlfcn\.h|spawn\.h|'
    r'sys/[^">]+|netdb\.h|netinet/[^">]+|arpa/[^">]+|curl/[^">]+|windows\.h|winsock[^">]*)[">]',
    re.MULTILINE,
)

_CPP_BLOCKED_CALL_RE = re.compile(
    r'(?:(?<![.\w])(?<!->)(?:std\s*::\s*)?(?:system|popen|pclose|fork|vfork|execv|execl|execve|execvp|'
    r'fopen|freopen|dlopen|dlsym|socket|connect|listen|accept|getenv|setenv|putenv|unlink)\s*\()'
    r'|\b(?:__asm__|asm)\s*(?:volatile\s*)?\(',
    re.MULTILINE,
)

_RUST_BLOCKED_RE = re.compile(
    r'\bstd\s*::\s*(?:fs|process|net|env|os|ffi)\b'
    r'|\bstd\s*::\s*\{[^}]*\b(?:fs|process|net|env|os|ffi)\b'
    r'|\b(?:include_str|include_bytes|option_env|env)\s*!'
    r'|\bextern\s+"C"',
    re.MULTILINE,
)

_GO_BLOCKED_IMPORTS = frozenset({
    "os", "os/exec", "syscall", "net", "net/http", "net/rpc", "net/smtp",
    "io/fs", "io/ioutil", "path/filepath", "plugin", "unsafe", "C",
    "runtime/cgo", "debug/elf", "debug/macho", "debug/pe",
})

_GO_DIRECTIVE_BLOCKED_RE = re.compile(r'//go:(?:linkname|embed|cgo_)', re.MULTILINE)

_TS_BLOCKED_RE = re.compile(
    r'(?<!\.)\brequire\s*\('
    r'|\bimport\s+(?:[^;\n]*\bfrom\s*)?["\'](?:node:)?(?:fs|fs/promises|child_process|net|http|https|http2|'
    r'dgram|dns|tls|os|process|vm|worker_threads|cluster|inspector|module|path|v8|wasi)[^"\']*["\']'
    r'|\bimport\s*\('
    r'|\bprocess\s*\.\s*(?:env|exit|kill|binding|dlopen|mainModule|cwd|chdir)\b'
    r'|(?<!\.)\b(?:eval|Function)\s*\('
    r'|\bglobalThis\s*\[\s*["\'](?:process|require|eval|Function)["\']\s*\]',
    re.MULTILINE,
)

# Lexer preserving string/char/raw literals so `"/*"` never swallows code across comments.
_C_LEX_RE = re.compile(
    r'('
    r'R"([A-Za-z0-9_]*)\(.*?\)\2"'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r'|`(?:\\.|[^`\\])*`'
    r')|/\*.*?\*/|//[^\n]*',
    re.DOTALL,
)

_RUST_LEX_RE = re.compile(
    r'('
    r'r(#*)"(?:.*?)"\2'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])'"
    r')|/\*.*?\*/|//[^\n]*',
    re.DOTALL,
)


def _run_isolated(cmd, *, timeout, cwd, env, preexec_fn=None, input=None):
    """Run subprocess in its own process group and SIGKILL the whole group on timeout."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=True,
        preexec_fn=preexec_fn,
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


def _clean_env(extra=None):
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": tempfile.gettempdir(),
        "LC_ALL": "C",
    }
    if extra:
        env.update(extra)
    return env


def _probe_tool(cmd, args=("--version",)):
    exe = shutil.which(cmd)
    if not exe:
        return {"available": False, "path": None, "version": None}
    try:
        p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=5)
        out = (p.stdout or p.stderr or "").strip().splitlines()
        return {"available": p.returncode == 0, "path": exe, "version": out[0][:120] if out else ""}
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "path": exe, "version": None}


def check_env() -> dict:
    """Inspect local compiler/runtime availability for all 6 polyglot languages."""
    return {
        "python": _probe_tool(sys.executable, ("--version",)),
        "sql": {"available": True, "path": "stdlib:sqlite3", "version": __import__("sqlite3").sqlite_version},
        "cpp": _probe_tool("g++", ("--version",)),
        "rust": _probe_tool("rustc", ("--version",)),
        "go": _probe_tool("go", ("version",)),
        "typescript": _probe_tool("node", ("--version",)),
    }


def _strip_c_comments(src: str, *, strip_strings: bool = False, rust: bool = False) -> str:
    rx = _RUST_LEX_RE if rust else _C_LEX_RE
    def _repl(m):
        lit = m.group(1)
        if lit is not None:
            return '""' if strip_strings else lit
        return " "
    return rx.sub(_repl, src)


def check_cpp_safety(code: str) -> str | None:
    if not code:
        return "empty code"
    if len(code.encode("utf-8")) > MAX_POLYGLOT_BYTES:
        return f"oversized code (>{MAX_POLYGLOT_BYTES} bytes)"
    no_comments = _strip_c_comments(code, strip_strings=False)
    m = _CPP_BLOCKED_INCLUDE_RE.search(no_comments)
    if m:
        return f"blocked C++ construct: {m.group(0).strip()[:48]}"
    no_strings = _strip_c_comments(code, strip_strings=True)
    m = _CPP_BLOCKED_CALL_RE.search(no_strings)
    if m:
        return f"blocked C++ construct: {m.group(0).strip()[:48]}"
    return None


def check_rust_safety(code: str, forbid_unsafe: bool = True) -> str | None:
    if not code:
        return "empty code"
    if len(code.encode("utf-8")) > MAX_POLYGLOT_BYTES:
        return f"oversized code (>{MAX_POLYGLOT_BYTES} bytes)"
    cleaned = _strip_c_comments(code, strip_strings=False, rust=True)
    m = _RUST_BLOCKED_RE.search(cleaned)
    if m:
        return f"blocked Rust construct: {m.group(0).strip()[:48]}"
    no_strings = _strip_c_comments(code, strip_strings=True, rust=True)
    if forbid_unsafe and re.search(r"\bunsafe\b", no_strings):
        return "blocked Rust construct: unsafe"
    return None


def _is_go_import_blocked(pkg: str) -> bool:
    if pkg in _GO_BLOCKED_IMPORTS:
        return True
    root = pkg.split("/", 1)[0]
    if root == "syscall":
        return True
    if root == "net" and pkg != "net/url":
        return True
    return False


def check_go_safety(code: str) -> str | None:
    if not code:
        return "empty code"
    if len(code.encode("utf-8")) > MAX_POLYGLOT_BYTES:
        return f"oversized code (>{MAX_POLYGLOT_BYTES} bytes)"
    if _GO_DIRECTIVE_BLOCKED_RE.search(code):
        return "blocked Go compiler directive"
    cleaned = _strip_c_comments(code, strip_strings=False)
    # Inspect single-line and parenthesized import blocks.
    for m in re.finditer(r'\bimport\s+(?:[a-zA-Z0-9_.]+\s+)?"([^"]+)"', cleaned):
        pkg = m.group(1)
        if _is_go_import_blocked(pkg):
            return f"blocked Go import: {pkg}"
    for blk in re.finditer(r'\bimport\s*\((.*?)\)', cleaned, flags=re.DOTALL):
        for m in re.finditer(r'"([^"]+)"', blk.group(1)):
            pkg = m.group(1)
            if _is_go_import_blocked(pkg):
                return f"blocked Go import: {pkg}"
    return None


_TS_METHOD_DEF_RE = re.compile(
    r'eval\s*\([^()"\'`\n]*\)[ \t]*(?::[ \t]*[A-Za-z0-9_<>\[\]|&., \t]+)?\{',
)
_TS_METHOD_PREFIX_RE = re.compile(
    r'(?:^|[{;,\n])[ \t]*(?:(?:public|private|protected|static|async|override|readonly)[ \t]+)*$'
)


def check_ts_safety(code: str) -> str | None:
    if not code:
        return "empty code"
    if len(code.encode("utf-8")) > MAX_POLYGLOT_BYTES:
        return f"oversized code (>{MAX_POLYGLOT_BYTES} bytes)"
    cleaned = _strip_c_comments(code, strip_strings=False)
    for m in _TS_BLOCKED_RE.finditer(cleaned):
        tok = m.group(0).strip()
        if (
            tok.startswith("eval")
            and _TS_METHOD_DEF_RE.match(cleaned, m.start())
            and _TS_METHOD_PREFIX_RE.search(cleaned[max(0, m.start() - 120):m.start()])
        ):
            continue
        return f"blocked TS/JS construct: {tok[:48]}"
    return None


def _parse_json_last_line(stdout: str, total: int, fallback_err: str, *, nonce: str | None = None) -> dict:
    for line in reversed((stdout or "").splitlines()):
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
    return {"ok": False, "passed": 0, "total": total, "error": fallback_err}


def _rlimit_cpu_only(secs: int):
    """Set CPU limit without RLIMIT_AS (ASan/Go reserve large virtual address space)."""
    def _pre():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (secs, secs))
        except Exception:
            pass
    return _pre


def _rlimit_cpu_mem(secs: int, mem_mb: int = 768):
    def _pre():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (secs, secs))
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024))
        except Exception:
            pass
    return _pre


def eval_cpp(spec: dict, code: str, *, use_asan: bool = True, timeout: float = RUN_TIMEOUT_S) -> dict:
    total = int(spec.get("total_tests", 1))
    err = check_cpp_safety(code)
    if err:
        return {"ok": False, "passed": 0, "total": total, "error": err}
    gxx = shutil.which("g++")
    if not gxx:
        return {"ok": False, "passed": 0, "total": total, "error": "toolchain_missing: g++"}
    with tempfile.TemporaryDirectory() as tmp:
        sol_name = spec.get("solution_file", "solution.hpp")
        with open(os.path.join(tmp, sol_name), "w", encoding="utf-8") as fh:
            fh.write(code + "\n")
        for extra_name, extra_src in (spec.get("extra_files") or {}).items():
            dest = os.path.join(tmp, extra_name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(extra_src)
        harness_path = os.path.join(tmp, "harness.cpp")
        with open(harness_path, "w", encoding="utf-8") as fh:
            fh.write(spec["harness"])
        out_bin = os.path.join(tmp, "runner")
        flags = ["-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror"]
        if use_asan and spec.get("asan", True):
            flags.append("-fsanitize=address,undefined")
        if spec.get("pthread"):
            flags.append("-pthread")
        sources = [harness_path] + [os.path.join(tmp, s) for s in (spec.get("compile_sources") or ())]
        try:
            comp = _run_isolated(
                [gxx, *flags, "-I", tmp, *sources, "-o", out_bin],
                timeout=COMPILE_TIMEOUT_S, cwd=tmp, env=_clean_env(),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "cpp compile timeout"}
        if comp.returncode != 0:
            msg = " | ".join((comp.stderr or "compile failed").strip().splitlines()[:4])[:320]
            return {"ok": False, "passed": 0, "total": total, "error": f"compile error: {msg}"}
        run_env = _clean_env({"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"})
        try:
            proc = _run_isolated(
                [out_bin], timeout=timeout, cwd=tmp, env=run_env,
                preexec_fn=_rlimit_cpu_only(max(3, int(timeout))),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "cpp runtime timeout"}
        if proc.returncode != 0:
            err_tail = " | ".join((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[:4])[:320]
            return {"ok": False, "passed": 0, "total": total, "error": err_tail}
        return _parse_json_last_line(proc.stdout, total, "malformed cpp harness output")


def _compile_env(extra=None):
    """Stripped env for invoking compilers (preserves rustup/cargo toolchain lookup)."""
    env = _clean_env(extra)
    home = os.environ.get("HOME", "")
    for var, sub in (("RUSTUP_HOME", ".rustup"), ("CARGO_HOME", ".cargo")):
        if os.environ.get(var):
            env[var] = os.environ[var]
        elif home and os.path.isdir(os.path.join(home, sub)):
            env[var] = os.path.join(home, sub)
    return env


def eval_rust(spec: dict, code: str, *, timeout: float = RUN_TIMEOUT_S) -> dict:
    total = int(spec.get("total_tests", 1))
    forbid_unsafe = bool(spec.get("forbid_unsafe", True))
    err = check_rust_safety(code, forbid_unsafe=forbid_unsafe)
    if err:
        return {"ok": False, "passed": 0, "total": total, "error": err}
    rustc = shutil.which("rustc")
    if not rustc:
        return {"ok": False, "passed": 0, "total": total, "error": "toolchain_missing: rustc"}
    with tempfile.TemporaryDirectory() as tmp:
        sol_name = spec.get("solution_file", "solution.rs")
        prefix = "#![forbid(unsafe_code)]\n" if forbid_unsafe else ""
        with open(os.path.join(tmp, sol_name), "w", encoding="utf-8") as fh:
            fh.write(code + "\n")
        for extra_name, extra_src in (spec.get("extra_files") or {}).items():
            dest = os.path.join(tmp, extra_name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(extra_src)
        main_path = os.path.join(tmp, "main.rs")
        with open(main_path, "w", encoding="utf-8") as fh:
            fh.write(prefix + spec["harness"])
        out_bin = os.path.join(tmp, "runner")
        try:
            comp = _run_isolated(
                [rustc, "--edition", "2021", "-O", "-D", "warnings", main_path, "-o", out_bin],
                timeout=COMPILE_TIMEOUT_S, cwd=tmp, env=_compile_env(),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "rust compile timeout"}
        if comp.returncode != 0:
            msg = " | ".join((comp.stderr or "compile failed").strip().splitlines()[:5])[:340]
            return {"ok": False, "passed": 0, "total": total, "error": f"compile error: {msg}"}
        try:
            proc = _run_isolated(
                [out_bin], timeout=timeout, cwd=tmp, env=_clean_env(),
                preexec_fn=_rlimit_cpu_mem(max(3, int(timeout)), 768),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "rust runtime timeout"}
        if proc.returncode != 0:
            err_tail = " | ".join((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[:4])[:320]
            return {"ok": False, "passed": 0, "total": total, "error": err_tail}
        return _parse_json_last_line(proc.stdout, total, "malformed rust harness output")


def eval_go(spec: dict, code: str, *, timeout: float = 15.0) -> dict:
    total = int(spec.get("total_tests", 1))
    err = check_go_safety(code)
    if err:
        return {"ok": False, "passed": 0, "total": total, "error": err}
    go_bin = shutil.which("go")
    if not go_bin:
        return {"ok": False, "passed": 0, "total": total, "error": "toolchain_missing: go"}
    os.makedirs(_GO_CACHE_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "go.mod"), "w", encoding="utf-8") as fh:
            fh.write("module bench\n\ngo 1.21\n")
        sol_name = spec.get("solution_file", "solution.go")
        with open(os.path.join(tmp, sol_name), "w", encoding="utf-8") as fh:
            fh.write(code + "\n")
        for extra_name, extra_src in (spec.get("extra_files") or {}).items():
            dest = os.path.join(tmp, extra_name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(extra_src)
        with open(os.path.join(tmp, "bench_test.go"), "w", encoding="utf-8") as fh:
            fh.write(spec["harness"])
        env = _clean_env({
            "GOCACHE": _GO_CACHE_DIR,
            "GOPATH": os.path.join(tmp, "gopath"),
            "GOMODCACHE": os.path.join(tmp, "gomodcache"),
            "GOPROXY": "off",
            "CGO_ENABLED": "1",
        })
        race_flag = ["-race"] if spec.get("race", True) else []
        try:
            proc = _run_isolated(
                [go_bin, "test", *race_flag, "-count=1", "-v", "-timeout", "8s", "."],
                timeout=timeout, cwd=tmp, env=env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "go test timeout"}
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "WARNING: DATA RACE" in combined:
            return {"ok": False, "passed": 0, "total": total, "error": "DATA RACE detected by go test -race"}
        res = _parse_json_last_line(proc.stdout, total, "")
        if res.get("error") == "" and "ok" in res and proc.returncode == 0:
            return res
        if proc.returncode != 0:
            if res.get("passed", 0) > 0 or (res.get("error") and res["error"] != ""):
                return {**res, "ok": False}
            lines = [ln.strip() for ln in combined.splitlines() if ln.strip() and not ln.startswith("===")]
            return {"ok": False, "passed": 0, "total": total, "error": " | ".join(lines[:5])[:340]}
        return res if res.get("error") != "" else {"ok": True, "passed": total, "total": total, "error": ""}


def eval_ts(spec: dict, code: str, *, timeout: float = RUN_TIMEOUT_S) -> dict:
    total = int(spec.get("total_tests", 1))
    err = check_ts_safety(code)
    if err:
        return {"ok": False, "passed": 0, "total": total, "error": err}
    node = shutil.which("node")
    if not node:
        return {"ok": False, "passed": 0, "total": total, "error": "toolchain_missing: node"}
    with tempfile.TemporaryDirectory() as tmp:
        sol_name = spec.get("solution_file", "solution.ts")
        with open(os.path.join(tmp, sol_name), "w", encoding="utf-8") as fh:
            fh.write(code + "\n")
        for extra_name, extra_src in (spec.get("extra_files") or {}).items():
            dest = os.path.join(tmp, extra_name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(extra_src)
        harness_path = os.path.join(tmp, "harness.ts")
        with open(harness_path, "w", encoding="utf-8") as fh:
            fh.write(spec["harness"])
        try:
            proc = _run_isolated(
                [node, "--disable-proto=throw", harness_path],
                timeout=timeout, cwd=tmp, env=_clean_env(),
                preexec_fn=_rlimit_cpu_only(max(4, int(timeout))),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "ts runtime timeout"}
        if proc.returncode != 0:
            err_tail = " | ".join((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[:5])[:340]
            return {"ok": False, "passed": 0, "total": total, "error": err_tail}
        return _parse_json_last_line(proc.stdout, total, "malformed ts harness output")


def eval_kernel_bench(spec: dict, files: dict[str, str], *, timeout: float = KERNEL_BENCH_TIMEOUT_S) -> dict:
    """Two-stage C++20 kernel evaluator:
    1) `-O1 -Wall -Wextra -Werror -fsanitize=address,undefined` exact correctness & UB check.
    2) `-O3 -march=native` interleaved A/B baseline-vs-candidate speedup measurement.
    Supports separate-TU candidate compilation + per-run nonce authentication to defeat
    `#undef BENCH_MODE`, `std::atexit` stdout spoofing, and cross-TU dead-store elimination.
    """
    total = int(spec.get("total_tests", 1))
    gxx = shutil.which("g++")
    if not gxx:
        return {"ok": False, "passed": 0, "total": total, "error": "toolchain_missing: g++"}
    for rel, src in files.items():
        err = check_cpp_safety(src)
        if err:
            return {"ok": False, "passed": 0, "total": total, "error": f"{rel}: {err}"}
    cand_wrapper = spec.get("candidate_wrapper")
    use_nonce = "MB_NONCE" in spec["hidden_harness"]
    nonce = secrets.token_hex(8) if use_nonce else None

    def _build_pair(tmp, flags, bench_mode, out_bin):
        harness_path = os.path.join(tmp, "hidden_bench.cpp")
        h_flags = [*flags, f"-DBENCH_MODE={bench_mode}"]
        if nonce is not None:
            h_flags.append(f'-DMB_NONCE="{nonce}"')
        if cand_wrapper:
            cand_src = os.path.join(tmp, "cand_tu.cpp")
            cand_obj = os.path.join(tmp, f"cand_{bench_mode}.o")
            c_obj = _run_isolated(
                [gxx, *flags, "-I", tmp, "-c", cand_src, "-o", cand_obj],
                timeout=COMPILE_TIMEOUT_S, cwd=tmp, env=_clean_env(),
            )
            if c_obj.returncode != 0:
                return c_obj
            return _run_isolated(
                [gxx, *h_flags, "-I", tmp, harness_path, cand_obj, "-o", out_bin],
                timeout=COMPILE_TIMEOUT_S, cwd=tmp, env=_clean_env(),
            )
        return _run_isolated(
            [gxx, *h_flags, "-I", tmp, harness_path, "-o", out_bin],
            timeout=COMPILE_TIMEOUT_S, cwd=tmp, env=_clean_env(),
        )

    with tempfile.TemporaryDirectory() as tmp:
        for rel, src in files.items():
            dest = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(src)
        if cand_wrapper:
            with open(os.path.join(tmp, "cand_tu.cpp"), "w", encoding="utf-8") as fh:
                fh.write(cand_wrapper)
        harness_path = os.path.join(tmp, "hidden_bench.cpp")
        with open(harness_path, "w", encoding="utf-8") as fh:
            fh.write(spec["hidden_harness"])

        # Stage 1: ASan/UBSan correctness check (fast mode via -DBENCH_MODE=0)
        bin_asan = os.path.join(tmp, "check_asan")
        try:
            c1 = _build_pair(
                tmp,
                ["-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined"],
                0, bin_asan,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "kernel asan compile timeout"}
        if c1.returncode != 0:
            msg = " | ".join((c1.stderr or "compile failed").strip().splitlines()[:4])[:320]
            return {"ok": False, "passed": 0, "total": total, "error": f"compile error: {msg}"}
        try:
            r1 = _run_isolated(
                [bin_asan], timeout=8.0, cwd=tmp,
                env=_clean_env({"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1"}),
                preexec_fn=_rlimit_cpu_only(8),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "kernel correctness timeout"}
        if r1.returncode != 0:
            msg = " | ".join((r1.stderr or r1.stdout or f"exit {r1.returncode}").strip().splitlines()[:4])[:320]
            return {"ok": False, "passed": 0, "total": total, "error": f"asan/correctness: {msg}"}
        res1 = _parse_json_last_line(r1.stdout, total, "malformed correctness output", nonce=nonce)
        if not res1.get("ok"):
            return res1

        # Stage 2: Optimized -O3 interleaved speedup benchmark (-DBENCH_MODE=1)
        bin_opt = os.path.join(tmp, "bench_opt")
        opt_flags = ["-std=c++20", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror"]
        try:
            c2 = _build_pair(tmp, opt_flags, 1, bin_opt)
            if c2.returncode != 0 and any(
                tok in (c2.stderr or "").lower()
                for tok in ("-march=native", "unknown target cpu", "bad value ('native')", "unrecognized command-line option")
            ):
                # Portable fallback ONLY when the toolchain itself rejects -march=native.
                c2 = _build_pair(tmp, ["-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror"], 1, bin_opt)
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": res1.get("passed", 0), "total": total, "error": "kernel opt compile timeout"}
        if c2.returncode != 0:
            msg = " | ".join((c2.stderr or "opt compile failed").strip().splitlines()[:4])[:320]
            return {"ok": False, "passed": res1.get("passed", 0), "total": total, "error": f"opt compile: {msg}"}
        try:
            r2 = _run_isolated(
                [bin_opt], timeout=timeout, cwd=tmp, env=_clean_env(),
                preexec_fn=_rlimit_cpu_only(max(6, int(timeout))),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": res1.get("passed", 0), "total": total, "error": "kernel benchmark timeout"}
        if r2.returncode != 0:
            msg = " | ".join((r2.stderr or r2.stdout or f"exit {r2.returncode}").strip().splitlines()[:4])[:320]
            return {"ok": False, "passed": res1.get("passed", 0), "total": total, "error": f"bench runtime: {msg}"}
        return _parse_json_last_line(r2.stdout, total, "malformed benchmark output", nonce=nonce)


def eval_ml_repo(spec: dict, files: dict[str, str], *, timeout: float = ML_EVAL_TIMEOUT_S) -> dict:
    """Evaluate a Python ML hillclimbing workspace against a hidden test script."""
    from .code_exec import check_python_ast

    total = int(spec.get("total_tests", 1))
    editable = set(spec.get("editable") or files.keys())
    for rel, src in files.items():
        if rel in editable and rel.endswith(".py"):
            ast_err = check_python_ast(
                src,
                extra_blocked_modules=spec.get("forbidden_modules", ()),
                extra_blocked_calls=spec.get("forbidden_calls", ()),
            )
            if ast_err:
                return {"ok": False, "passed": 0, "total": total, "error": f"{rel}: {ast_err}"}
    with tempfile.TemporaryDirectory() as tmp:
        for rel, src in files.items():
            dest = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(src)
        harness = (
            "import sys\n"
            "try:\n"
            "    import resource\n"
            f"    resource.setrlimit(resource.RLIMIT_CPU, ({int(timeout)}, {int(timeout)}))\n"
            "    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))\n"
            "except Exception:\n"
            "    pass\n"
            f"sys.path.insert(0, {tmp!r})\n"
            + spec["hidden_harness"]
        )
        try:
            proc = _run_isolated(
                [sys.executable, "-I", "-c", harness],
                timeout=timeout + 1.0, cwd=tmp,
                env=_clean_env({"PYTHONDONTWRITEBYTECODE": "1"}),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "ml eval timeout"}
        if proc.returncode != 0:
            msg = " | ".join((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[-4:])[:340]
            return {"ok": False, "passed": 0, "total": total, "error": msg}
        return _parse_json_last_line(proc.stdout, total, "malformed ml eval output")
