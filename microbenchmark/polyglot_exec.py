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
MAX_POLYGLOT_BYTES = 524_288

# Shared warm Go build cache in tempdir so `go test -race` takes ~0.5s instead of ~10s.
_GO_CACHE_DIR = os.path.join(tempfile.gettempdir(), "microbenchmark_gocache")

_CPP_ALLOWED_HEADERS = frozenset({
    "algorithm", "any", "array", "atomic", "barrier", "bit", "bitset",
    "cassert", "cctype", "cerrno", "cfenv", "cfloat", "charconv", "chrono",
    "cinttypes", "climits", "cmath", "compare", "complex", "concepts",
    "condition_variable", "cstddef", "cstdint", "cstdlib", "cstring", "ctime",
    "cwchar", "cwctype", "deque", "exception", "expected", "forward_list",
    "functional", "future", "initializer_list", "iomanip", "ios", "iosfwd",
    "iostream", "istream", "iterator", "latch", "limits", "list", "locale",
    "map", "memory", "memory_resource", "mutex", "new", "numbers", "numeric",
    "optional", "ostream", "queue", "random", "ranges", "ratio", "regex",
    "scoped_allocator", "semaphore", "set", "shared_mutex", "source_location",
    "span", "sstream", "stack", "stdexcept", "stop_token", "string",
    "string_view", "system_error", "thread", "tuple", "type_traits",
    "typeindex", "typeinfo", "unordered_map", "unordered_set", "utility",
    "valarray", "variant", "vector", "version",
    "immintrin.h", "x86intrin.h", "arm_neon.h",
    "math.h", "stdint.h", "stddef.h", "string.h", "stdlib.h", "limits.h",
    "float.h", "assert.h", "ctype.h", "inttypes.h",
})

_CPP_BLOCKED_LOCAL_HEADERS = frozenset({
    "stdio.h", "unistd.h", "fcntl.h", "dlfcn.h", "spawn.h", "netdb.h", "windows.h",
})

_CPP_BLOCKED_CALL_RE = re.compile(
    r'(?:(?<![.\w])(?<!->)(?:std\s*::\s*)?(?:system|popen|pclose|fork|vfork|'
    r'execv|execl|execve|execvp|execlp|execle|execvpe|fexecve|posix_spawn|posix_spawnp|'
    r'fopen|freopen|dlopen|dlsym|socket|connect|listen|accept|getenv|setenv|putenv|unsetenv|clearenv|'
    r'mkstemp|mkdtemp|mkostemp|mkstemps|mkostemps|realpath|posix_openpt|grantpt|unlockpt|ptsname|'
    r'unlink|unlinkat|rmdir|symlink|symlinkat|truncate|ftruncate|chmod|fchmod|chown|fchown|lchown|'
    r'chroot|chdir|fchdir|openat|renameat|linkat|mknod|mkfifo|kill|killpg|pipe|pipe2|dup|dup2|dup3|syscall)\b)'
    r'|\b(?:__asm__|__asm|asm|rdbuf|streambuf)\b'
    r'|\bextern\s*"[^"]*"',
    re.MULTILINE,
)

_CPP_BLOCKED_DEFINE_RE = re.compile(
    r'^[ \t]*#[ \t]*define[ \t]+(?:'
    r'check|main|passed|total|err|std|cout|cerr|true|false|MB_NONCE|printf|puts'
    r'|if|else|for|while|do|switch|case|default|return|break|continue|goto'
    r'|try|catch|throw|bool|int|auto|void|const|constexpr|static|inline|extern'
    r'|struct|class|namespace|using|template|typename|sizeof|decltype|operator'
    r'|new|delete|nullptr|public|private|protected|virtual|override|final|noexcept'
    r')\b',
    re.MULTILINE,
)

_RUST_BLOCKED_RE = re.compile(
    r'\b(?:r#)?std\s*::\s*(?:(?:r#)?(?:fs|process|net|env|os|ffi|path)\b|(?:self\s*::\s*)*(?:self\s+as\b|\*))'
    r'|(?<![A-Za-z0-9_])::\s*(?:r#)?(?:fs|process|net|env|os|ffi|path)\b'
    r'|\b(?:r#)?std\s+as\b'
    r'|\bextern\s+crate\b'
    r'|\bmacro_rules\s*!'
    r'|\b(?:include|include_str|include_bytes|option_env|env)\s*!'
    r'|#\s*!?\s*\[[^\]]*\bpath\s*='
    r'|\bcfg_attr\s*\('
    r'|\bextern\s+(?:r#*)?"[^"]+"',
    re.MULTILINE,
)

_GO_ALLOWED_IMPORTS = frozenset({
    "bufio", "bytes", "cmp", "container/heap", "container/list", "container/ring",
    "context", "crypto/sha256", "encoding/base64", "encoding/binary",
    "encoding/hex", "encoding/json", "errors", "fmt", "hash", "hash/fnv",
    "iter", "maps", "math", "math/big", "math/bits", "math/rand", "math/rand/v2",
    "net/url", "regexp", "runtime", "slices", "sort", "strconv", "strings",
    "sync", "sync/atomic", "time", "unicode", "unicode/utf8",
})

_GO_DIRECTIVE_BLOCKED_RE = re.compile(r'//go:(?:linkname|embed|cgo_)', re.MULTILINE)

_TS_HARD_BLOCKED_RE = re.compile(
    r'(?<!\.)\brequire\s*\('
    r'|\bimport\s*\('
    r'|\bglobalThis\b'
    r'|\.\s*constructor\b'
    r'|\[\s*["\'`]constructor["\'`]\s*\]',
    re.MULTILINE | re.DOTALL,
)

_TS_BLOCKED_RE = re.compile(
    r'(?<![.\w])\bprocess\b(?!\s*:)'
    r'|(?<!\.)\b(?:eval|Function)\s*\('
    r'|(?<![.\w])\b(?:global|window)\b(?!\s*:)'
    r'|\bself\s*\[',
    re.MULTILINE | re.DOTALL,
)

# Lexer preserving string/char/raw literals so `"/*"` never swallows code across comments.
_C_LEX_RE = re.compile(
    r'('
    r'R"([A-Za-z0-9_]*)\(.*?\)\2"'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\\n])*'"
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


_MIN_NODE_TS = (22, 6, 0)
_NODE_TS_CACHE: dict[tuple[str, int, int], dict] = {}


def _parse_node_version(ver_str: str | None) -> tuple[int, int, int] | None:
    if not ver_str:
        return None
    m = re.search(r"\bv?(\d+)\.(\d+)\.(\d+)\b", str(ver_str))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _node_ts_flags(ver: tuple[int, int, int]) -> list[str]:
    """Return Node CLI flags needed to execute .ts files directly via type-stripping."""
    major, minor, _ = ver
    if (major == 22 and 6 <= minor < 18) or (major == 23 and minor < 6):
        return ["--experimental-strip-types", "--no-warnings=ExperimentalWarning"]
    return []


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


def _probe_node_ts(*, use_cache: bool = True) -> dict:
    """Probe Node.js and verify it actually supports native TypeScript execution (>= 22.6)."""
    exe = shutil.which("node")
    if not exe:
        return {
            "available": False,
            "path": None,
            "version": None,
            "ts_flags": [],
            "error": "node not found (install Node.js >= 22.18 LTS; minimum 22.6 for native TypeScript)",
        }
    cache_key = None
    if use_cache:
        try:
            st = os.stat(exe)
            cache_key = (exe, st.st_mtime_ns, st.st_size)
            cached = _NODE_TS_CACHE.get(cache_key)
            if cached is not None:
                return dict(cached)
        except OSError:
            cache_key = None

    base = _probe_tool("node", ("--version",))
    ver_str = base.get("version")
    ver = _parse_node_version(ver_str)
    if not base.get("available") or ver is None:
        res = {
            "available": False,
            "path": exe,
            "version": ver_str,
            "ts_flags": [],
            "error": f"failed to determine Node.js version ({ver_str or 'no output'})",
        }
        if cache_key is not None:
            _NODE_TS_CACHE[cache_key] = dict(res)
        return res
    if ver < _MIN_NODE_TS:
        res = {
            "available": False,
            "path": exe,
            "version": ver_str,
            "ts_flags": [],
            "error": (
                f"Node.js >= 22.6 required for native TypeScript execution (found {ver_str}; "
                "Ubuntu 24.04 default apt nodejs is v18 — install Node.js >= 22.18 LTS)"
            ),
        }
        if cache_key is not None:
            _NODE_TS_CACHE[cache_key] = dict(res)
        return res

    ts_flags = _node_ts_flags(ver)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            smoke = os.path.join(tmp, "__mb_smoke.ts")
            with open(smoke, "w", encoding="utf-8") as fh:
                fh.write("const x: number = 42;\nawait Promise.resolve();\nconsole.log(x);\n")
            p = subprocess.run(
                [exe, *ts_flags, "--disable-proto=throw", "--disallow-code-generation-from-strings", smoke],
                capture_output=True, text=True, timeout=5, cwd=tmp, env=_clean_env(),
            )
            ok = p.returncode == 0 and "42" in (p.stdout or "").splitlines()
            if ok:
                res = {"available": True, "path": exe, "version": ver_str, "ts_flags": ts_flags}
            else:
                tail = " | ".join(((p.stderr or p.stdout or f"exit {p.returncode}").strip().splitlines())[:3])[:220]
                res = {
                    "available": False,
                    "path": exe,
                    "version": ver_str,
                    "ts_flags": ts_flags,
                    "error": f"Node.js {ver_str} failed native TypeScript smoke test: {tail}",
                }
    except (OSError, subprocess.SubprocessError) as exc:
        res = {
            "available": False,
            "path": exe,
            "version": ver_str,
            "ts_flags": ts_flags,
            "error": f"Node.js {ver_str} TypeScript smoke test error: {exc}",
        }
    if cache_key is not None:
        _NODE_TS_CACHE[cache_key] = dict(res)
    return res


def check_env() -> dict:
    """Inspect local compiler/runtime availability for all 6 polyglot languages."""
    return {
        "python": _probe_tool(sys.executable, ("--version",)),
        "sql": {"available": True, "path": "stdlib:sqlite3", "version": __import__("sqlite3").sqlite_version},
        "cpp": _probe_tool("g++", ("--version",)),
        "rust": _probe_tool("rustc", ("--version",)),
        "go": _probe_tool("go", ("version",)),
        "typescript": _probe_node_ts(use_cache=False),
    }


def required_toolchains(cases) -> set[str]:
    """Return the set of compiler/runtime keys required to evaluate `cases` with `--allow-exec`."""
    kind_map = {
        "cpp_exec": "cpp",
        "kernel_bench": "cpp",
        "rust_exec": "rust",
        "go_exec": "go",
        "ts_exec": "typescript",
        "sql_exec": "sql",
        "code_exec": "python",
        "repo_exec": "python",
        "ml_eval": "python",
        "regex_exec": "python",
    }
    needed: set[str] = set()
    for c in cases:
        kind = c.get("kind")
        if kind in kind_map:
            needed.add(kind_map[kind])
        elif kind == "agent_repo":
            spec = c.get("spec") or {}
            lang = str(spec.get("lang") or c.get("language") or "python").strip().lower()
            if lang in ("cpp", "c++"):
                needed.add("cpp")
            elif lang == "rust":
                needed.add("rust")
            elif lang == "go":
                needed.add("go")
            elif lang in ("typescript", "ts"):
                needed.add("typescript")
            elif lang == "sql":
                needed.add("sql")
            else:
                needed.add("python")
    return needed


def preflight_toolchains(cases, *, env: dict | None = None) -> dict:
    """Verify every toolchain needed by `cases` is installed & functional before running."""
    needed = required_toolchains(cases)
    if not needed:
        return {}
    checked_env = check_env() if env is None else env
    problems = []
    for lang in sorted(needed):
        info = checked_env.get(lang) or {}
        if not info.get("available"):
            ver = info.get("version")
            detail = info.get("error") or (f"found {ver}" if ver else "not installed or not on PATH")
            problems.append(f"  - {lang}: {detail}")
    if problems:
        raise RuntimeError(
            "Toolchain preflight failed for --allow-exec manifest "
            f"(required: {', '.join(sorted(needed))}):\n" + "\n".join(problems) + "\n"
            "Run `python3 -m microbenchmark check-env` to inspect your environment before running."
        )
    return checked_env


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
    # Normalize line endings & exotic horizontal whitespace (\f, \v), collapse line continuations,
    # and strip C++20 numeric digit separators (1'000) before lexing.
    unfolded = code.replace("\r\n", "\n").replace("\r", "\n").replace("\f", " ").replace("\v", " ")
    unfolded = re.sub(r'\\\n', '', unfolded)
    unfolded = re.sub(r"(?<=[0-9A-Fa-f])'(?=[0-9A-Fa-f])", '', unfolded)
    no_comments = _strip_c_comments(unfolded, strip_strings=False)
    norm_pp = re.sub(r'(^[ \t]*)%:', r'\1#', no_comments, flags=re.MULTILINE)
    for m in re.finditer(r'^[ \t]*#[ \t]*include[ \t]*([^\n]*)', norm_pp, flags=re.MULTILINE):
        rhs = m.group(1).strip()
        m_ang = re.match(r'^<([^>\n]+)>$', rhs)
        m_quo = re.match(r'^"([^"\n]+)"$', rhs)
        if m_ang:
            hdr = m_ang.group(1).strip()
            if hdr not in _CPP_ALLOWED_HEADERS:
                return f"blocked C++ #include: <{hdr}>"
        elif m_quo:
            hdr = m_quo.group(1).strip()
            if (
                "/" in hdr or "\\" in hdr or ".." in hdr
                or hdr in _CPP_BLOCKED_LOCAL_HEADERS
                or not re.match(r'^[A-Za-z0-9_.-]+$', hdr)
                or (hdr not in _CPP_ALLOWED_HEADERS and not hdr.endswith((".hpp", ".hh", ".hxx")))
            ):
                return f'blocked C++ #include: "{hdr}"'
        else:
            return f"blocked C++ indirect #include: {rhs[:40]}"
    dm = _CPP_BLOCKED_DEFINE_RE.search(norm_pp)
    if dm:
        return f"blocked C++ #define: {dm.group(0).strip()[:48]}"
    no_strings = _strip_c_comments(unfolded, strip_strings=True)
    if "##" in no_strings or "%:%:" in no_strings:
        return "blocked C++ preprocessor token-pasting (##)"
    m = _CPP_BLOCKED_CALL_RE.search(no_strings)
    if m:
        return f"blocked C++ construct: {m.group(0).strip()[:48]}"
    return None


def _strip_ts_comments_and_strings(code: str, *, strip_strings: bool = True) -> str:
    """Strip JS/TS comments (and optionally plain strings) with regex-literal and `${...}` template awareness."""
    out: list[str] = []
    i, n = 0, len(code)
    tmpl_brace_stack: list[int] = []  # brace depth for each open `${...}` inside a template literal

    def _prev_token_is_regex_ctx() -> bool:
        k = len(out) - 1
        while k >= 0 and not out[k].strip():
            k -= 1
        if k < 0:
            return True
        tail = out[k].rstrip()
        if not tail:
            return True
        last_ch = tail[-1]
        if last_ch in "+-":
            # Postfix `++` / `--` ends an expression (division follows, NOT regex literal).
            prev2 = ("".join(out[max(0, k - 2):k + 1]).rstrip())[-2:]
            if prev2 in ("++", "--"):
                return False
            return True
        if last_ch in "(=,:[!&|?;{}~*^%<>\n":
            return True
        if last_ch == ")":
            # `if (...) /re/`, `while (...) /re/`, `for (...) /re/`, `with (...) /re/` start a statement (regex context).
            # Walk backward across `out` to find the matching `(` and the full identifier immediately before it,
            # ensuring it is NOT a member call like `o.if() / 2`.
            depth = 0
            open_pos = None
            idx = k
            while idx >= 0 and open_pos is None:
                seg = out[idx] if idx < k else tail
                for p in range(len(seg) - 1, -1, -1):
                    c = seg[p]
                    if c == ")":
                        depth += 1
                    elif c == "(":
                        depth -= 1
                        if depth == 0:
                            open_pos = (idx, p)
                            break
                idx -= 1
            if open_pos is None:
                return False
            oi, op = open_pos
            # Collect characters preceding `(` backward, skipping whitespace first, then identifier, then checking for `.`.
            buf = []
            ci, cp = oi, op - 1
            while ci >= 0 and len(buf) < 64:
                seg = out[ci]
                while cp >= 0 and len(buf) < 64:
                    buf.append(seg[cp])
                    cp -= 1
                ci -= 1
                if ci >= 0:
                    cp = len(out[ci]) - 1
            before_open = "".join(reversed(buf)).rstrip()
            m_kw = re.search(r'(?<!\.)\b(if|while|for|with)$', before_open)
            return m_kw is not None
        # Collect trailing identifier characters across recent chunks.
        ident = []
        idx = k
        while idx >= 0 and len(ident) < 16:
            seg = out[idx] if idx < k else tail
            for c in reversed(seg):
                if c.isalnum() or c in "_$":
                    ident.append(c)
                else:
                    idx = -1
                    break
            idx -= 1
        kw = "".join(reversed(ident))
        return kw in (
            "return", "case", "throw", "in", "of", "typeof", "void",
            "delete", "new", "yield", "await", "else", "do",
        )

    while i < n:
        ch = code[i]
        if tmpl_brace_stack:
            if ch == "{":
                tmpl_brace_stack[-1] += 1
                out.append(ch)
                i += 1
                continue
            if ch == "}":
                tmpl_brace_stack[-1] -= 1
                if tmpl_brace_stack[-1] == 0:
                    tmpl_brace_stack.pop()
                    out.append("}")
                    i += 1
                    while i < n:
                        c2 = code[i]
                        if c2 == "\\" and i + 1 < n:
                            if not strip_strings:
                                out.append(code[i:i + 2])
                            i += 2
                        elif c2 == "`":
                            out.append('"' if strip_strings else "`")
                            i += 1
                            break
                        elif c2 == "$" and i + 1 < n and code[i + 1] == "{":
                            out.append("${")
                            tmpl_brace_stack.append(1)
                            i += 2
                            break
                        else:
                            if not strip_strings or c2 == "\n":
                                out.append(c2)
                            i += 1
                    continue
                out.append(ch)
                i += 1
                continue
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        if ch == "/":
            if _prev_token_is_regex_ctx():
                j = i + 1
                in_cc = False
                closed = False
                while j < n and code[j] != "\n":
                    rc = code[j]
                    if rc == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if rc == "[":
                        in_cc = True
                    elif rc == "]":
                        in_cc = False
                    elif rc == "/" and not in_cc:
                        j += 1
                        while j < n and code[j].isalpha():
                            j += 1
                        closed = True
                        break
                    j += 1
                if closed:
                    out.append("/_/" if strip_strings else code[i:j])
                    i = j
                    continue
        if ch in ('"', "'"):
            q = ch
            start = i
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                elif code[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            if strip_strings:
                out.append('""' + ("\n" * code[start:i].count("\n")))
            else:
                out.append(code[start:i])
            continue
        if ch == "`":
            out.append('"' if strip_strings else "`")
            i += 1
            while i < n:
                c2 = code[i]
                if c2 == "\\" and i + 1 < n:
                    if not strip_strings:
                        out.append(code[i:i + 2])
                    i += 2
                elif c2 == "`":
                    out.append('"' if strip_strings else "`")
                    i += 1
                    break
                elif c2 == "$" and i + 1 < n and code[i + 1] == "{":
                    out.append("${")
                    tmpl_brace_stack.append(1)
                    i += 2
                    break
                else:
                    if not strip_strings or c2 == "\n":
                        out.append(c2)
                    i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _rust_has_blocked_std_group(cleaned: str) -> str | None:
    """Scan balanced `std::{ ... }` (including `std::self::{ ... }` and nested braces) for blocked modules, globs, or `std` self-aliases."""
    blocked_mod = re.compile(r"\b(?:r#)?(?:fs|process|net|env|os|ffi|path)\b")
    for m in re.finditer(r"\b(?:r#)?std\s*::\s*(?:self\s*::\s*)*\{", cleaned):
        depth = 1
        i = m.end()
        n = len(cleaned)
        # Track for each brace level whether it is directly rooted at `std` (True) vs inside a safe submodule like `collections::{...}` (False).
        std_root_stack = [True]
        std_root_chars: list[str] = []
        while i < n and depth > 0:
            ch = cleaned[i]
            if ch == "{":
                # If preceded by `::` after a submodule identifier (not redundant `{` / `,` / `std::` / `self::`), this brace enters a submodule.
                prev = cleaned[m.end():i].rstrip()
                in_submod = prev.endswith("::") and not re.search(r"(?:^|[,{])\s*(?:(?:r#)?std|self)\s*::$", prev)
                std_root_stack.append(std_root_stack[-1] and not in_submod)
                depth += 1
            elif ch == "}":
                depth -= 1
                if std_root_stack:
                    std_root_stack.pop()
                if std_root_stack and std_root_stack[-1]:
                    std_root_chars.append(",")
            elif std_root_stack[-1]:
                std_root_chars.append(ch)
            i += 1
        tree = cleaned[m.end():i - 1]
        bm = blocked_mod.search(tree)
        if bm:
            return f"blocked Rust std::{bm.group(0)} import"
        std_root_text = "".join(std_root_chars)
        if re.search(r"(?:^|,)\s*(?:self\s*::\s*)*\*\s*(?:,|$)", std_root_text):
            return "blocked Rust std::* glob import"
        if re.search(r"(?:^|,)\s*(?:self\s*::\s*)*self\s+as\b", std_root_text):
            return "blocked Rust std::{self as ...} alias"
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
    grp_err = _rust_has_blocked_std_group(cleaned)
    if grp_err:
        return grp_err
    no_strings = _strip_c_comments(code, strip_strings=True, rust=True)
    if forbid_unsafe and re.search(r"\bunsafe\b", no_strings):
        return "blocked Rust construct: unsafe"
    return None


def _is_go_import_blocked(pkg: str) -> bool:
    if "\\" in pkg:
        return True
    return pkg not in _GO_ALLOWED_IMPORTS


def check_go_safety(code: str) -> str | None:
    if not code:
        return "empty code"
    if len(code.encode("utf-8")) > MAX_POLYGLOT_BYTES:
        return f"oversized code (>{MAX_POLYGLOT_BYTES} bytes)"
    if _GO_DIRECTIVE_BLOCKED_RE.search(code):
        return "blocked Go compiler directive"
    cleaned = _strip_c_comments(code, strip_strings=False)
    # Inspect single-line and parenthesized import blocks (both "..." and raw `...` strings, Unicode/whitespace-free aliases).
    for m in re.finditer(r'\bimport\s*(?:[\w.]+\s*)?(?:"([^"]+)"|`([^`]+)`)', cleaned):
        pkg = m.group(1) if m.group(1) is not None else m.group(2)
        if _is_go_import_blocked(pkg):
            return f"blocked Go import: {pkg}"
    for blk in re.finditer(r'\bimport\s*\(((?:[^)"`]|"(?:\\.|[^"\\])*"|`[^`]*`)*)\)', cleaned, flags=re.DOTALL):
        for m in re.finditer(r'"([^"]+)"|`([^`]+)`', blk.group(1)):
            pkg = m.group(1) if m.group(1) is not None else m.group(2)
            if _is_go_import_blocked(pkg):
                return f"blocked Go import: {pkg}"
    return None


_TS_METHOD_DEF_RE = re.compile(
    r'eval\s*\([^()"\'`\n]*\)[ \t]*(?::[ \t]*[A-Za-z0-9_<>\[\]|&., \t]+)?\{',
)
_TS_METHOD_PREFIX_RE = re.compile(
    r'(?:^|[{;,\n])[ \t]*(?:(?:public|private|protected|static|async|override|readonly)[ \t]+)*$'
)


def _decode_js_escapes(src: str) -> str:
    """Decode JS \\uXXXX, \\u{...}, and \\xXX escapes so identifier/key escapes cannot evade static checks."""
    def _u_repl(m):
        try:
            cp = int(m.group(1) or m.group(2), 16)
            return chr(cp) if 0 <= cp <= 0x10FFFF else m.group(0)
        except (ValueError, OverflowError):
            return m.group(0)
    out = re.sub(r'\\u\{([0-9A-Fa-f]+)\}|\\u([0-9A-Fa-f]{4})', _u_repl, src)
    return re.sub(r'\\x([0-9A-Fa-f]{2})', lambda m: chr(int(m.group(1), 16)), out)


def check_ts_safety(code: str) -> str | None:
    if not code:
        return "empty code"
    if len(code.encode("utf-8")) > MAX_POLYGLOT_BYTES:
        return f"oversized code (>{MAX_POLYGLOT_BYTES} bytes)"
    cleaned = _decode_js_escapes(_strip_ts_comments_and_strings(code, strip_strings=False))
    # Strict import/re-export allowlist: only relative "./..." specifiers (no ".." or bare/node:/data: specifiers).
    # Match actual ES module `import` and `export {...|*} from` forms (including `$` identifiers, ES2022 string-literal
    # namespace names `export * as "x" from "..."`, and minified spacing) so `export const x = "from"` never false-positives.
    _ts_import_re = (
        r'\bimport\s*(?:(?:type\b\s*)?(?:[*]\s*as\s+[\w$]+|\{[^}]*\}|[\w$]+(?:\s*,\s*(?:\{[^}]*\}|[*]\s*as\s+[\w$]+))?)\s*\bfrom\s*)?["\']([^"\']+)["\']'
        r'|\bexport\s*(?:type\b\s*)?(?:[*](?:\s*as\s*(?:[\w$]+|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'))?|\{[^}]*\})\s*\bfrom\s*["\']([^"\']+)["\']'
    )
    for m in re.finditer(_ts_import_re, cleaned, flags=re.DOTALL):
        spec = m.group(1) if m.group(1) is not None else m.group(2)
        if not spec.startswith("./") or ".." in spec.split("/"):
            return f"blocked TS/JS import: {spec[:48]}"
    hm = _TS_HARD_BLOCKED_RE.search(cleaned)
    if hm:
        return f"blocked TS/JS construct: {hm.group(0).strip()[:48]}"
    no_strings = _decode_js_escapes(_strip_ts_comments_and_strings(code))
    for m in _TS_BLOCKED_RE.finditer(no_strings):
        tok = m.group(0).strip()
        if (
            tok.startswith("eval")
            and _TS_METHOD_DEF_RE.match(no_strings, m.start())
            and _TS_METHOD_PREFIX_RE.search(no_strings[max(0, m.start() - 120):m.start()])
        ):
            continue
        return f"blocked TS/JS construct: {tok[:48]}"
    return None


def _inject_harness_nonce(harness_src: str, lang: str, nonce: str) -> tuple[str, str | None]:
    """Inject a per-run verdict nonce into a trusted harness's JSON output line."""
    if lang == "cpp":
        needle = '{\\"ok\\":'
        repl = f'{{\\"nonce\\":\\"{nonce}\\",\\"ok\\":'
    elif lang == "rust":
        needle = '{{\\"ok\\":'
        repl = f'{{{{\\"nonce\\":\\"{nonce}\\",\\"ok\\":'
    elif lang == "go":
        needle = '{\\"ok\\":'
        repl = f'{{\\"nonce\\":\\"{nonce}\\",\\"ok\\":'
    elif lang == "ts":
        needle = 'JSON.stringify({ ok:'
        repl = f'JSON.stringify({{ nonce: "{nonce}", ok:'
    else:
        return harness_src, None
    if needle in harness_src:
        return harness_src.replace(needle, repl), nonce
    return harness_src, None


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
        harness_src, nonce = _inject_harness_nonce(spec["harness"], "cpp", secrets.token_hex(12))
        # Auto-#undef every macro defined by candidate sources immediately after the last local #include "..."
        # so no candidate #define can ever hijack harness.cpp identifiers.
        cand_macros: list[str] = []
        seen_macros: set[str] = set()
        for src in (code, *(spec.get("extra_files") or {}).values()):
            norm_src = src.replace("\r\n", "\n").replace("\r", "\n").replace("\f", " ").replace("\v", " ")
            norm = _strip_c_comments(re.sub(r"\\\n", "", norm_src), strip_strings=False).replace("%:", "#")
            for mm in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)", norm, re.MULTILINE):
                mname = mm.group(1)
                if mname not in seen_macros:
                    seen_macros.add(mname)
                    cand_macros.append(mname)
        if cand_macros:
            undef_block = "\n" + "\n".join(f"#undef {mname}" for mname in cand_macros) + "\n"
            inc_matches = list(re.finditer(r'^[ \t]*#[ \t]*include[ \t]*"[^"]+"[^\n]*', harness_src, re.MULTILINE))
            if inc_matches:
                pos = inc_matches[-1].end()
                harness_src = harness_src[:pos] + undef_block + harness_src[pos:]
        harness_path = os.path.join(tmp, "harness.cpp")
        with open(harness_path, "w", encoding="utf-8") as fh:
            fh.write(harness_src)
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
        try:
            os.unlink(harness_path)
        except OSError:
            pass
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
        return _parse_json_last_line(proc.stdout, total, "malformed cpp harness output", nonce=nonce)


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
        harness_src, nonce = _inject_harness_nonce(spec["harness"], "rust", secrets.token_hex(12))
        main_path = os.path.join(tmp, "main.rs")
        with open(main_path, "w", encoding="utf-8") as fh:
            fh.write(prefix + harness_src)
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
            os.unlink(main_path)
        except OSError:
            pass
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
        return _parse_json_last_line(proc.stdout, total, "malformed rust harness output", nonce=nonce)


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
        harness_src, nonce = _inject_harness_nonce(spec["harness"], "go", secrets.token_hex(12))
        with open(os.path.join(tmp, "bench_test.go"), "w", encoding="utf-8") as fh:
            fh.write(harness_src)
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
        res = _parse_json_last_line(proc.stdout, total, "malformed go harness output", nonce=nonce)
        if proc.returncode != 0:
            if res.get("passed", 0) > 0 or (res.get("error") and res["error"] != "malformed go harness output"):
                return {**res, "ok": False}
            lines = [ln.strip() for ln in combined.splitlines() if ln.strip() and not ln.startswith("===")]
            return {"ok": False, "passed": 0, "total": total, "error": " | ".join(lines[:5])[:340]}
        return res


def eval_ts(spec: dict, code: str, *, timeout: float = RUN_TIMEOUT_S) -> dict:
    total = int(spec.get("total_tests", 1))
    err = check_ts_safety(code)
    if err:
        return {"ok": False, "passed": 0, "total": total, "error": err}
    node_info = _probe_node_ts(use_cache=True)
    node = node_info.get("path")
    if not node:
        return {"ok": False, "passed": 0, "total": total, "error": "toolchain_missing: node"}
    if not node_info.get("available"):
        reason = node_info.get("error") or f"unsupported node {node_info.get('version') or ''}".strip()
        return {"ok": False, "passed": 0, "total": total, "error": f"toolchain_unsupported: {reason}"}
    ts_flags = list(node_info.get("ts_flags") or ())
    with tempfile.TemporaryDirectory() as tmp:
        sol_name = spec.get("solution_file", "solution.ts")
        with open(os.path.join(tmp, sol_name), "w", encoding="utf-8") as fh:
            fh.write(code + "\n")
        for extra_name, extra_src in (spec.get("extra_files") or {}).items():
            dest = os.path.join(tmp, extra_name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(extra_src)
        harness_src, nonce = _inject_harness_nonce(spec["harness"], "ts", secrets.token_hex(12))
        harness_path = os.path.join(tmp, "harness.ts")
        with open(harness_path, "w", encoding="utf-8") as fh:
            fh.write(harness_src)
        entry_path = os.path.join(tmp, "__mb_entry.ts")
        with open(entry_path, "w", encoding="utf-8") as fh:
            fh.write(
                'Object.defineProperty(globalThis, "process", { value: undefined, writable: false, configurable: false });\n'
                'Object.freeze(Object.prototype);\n'
                'Object.freeze(Function.prototype);\n'
                'Object.freeze(JSON);\n'
                'Object.freeze(console);\n'
                'await import("./harness.ts");\n'
            )
        try:
            proc = _run_isolated(
                [node, *ts_flags, "--disable-proto=throw", "--disallow-code-generation-from-strings", entry_path],
                timeout=timeout, cwd=tmp, env=_clean_env(),
                preexec_fn=_rlimit_cpu_only(max(4, int(timeout))),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "ts runtime timeout"}
        if proc.returncode != 0:
            err_tail = " | ".join((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[:5])[:340]
            return {"ok": False, "passed": 0, "total": total, "error": err_tail}
        return _parse_json_last_line(proc.stdout, total, "malformed ts harness output", nonce=nonce)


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
    from .code_exec import check_python_ast, _PY_AUDIT_HOOK_CODE

    total = int(spec.get("total_tests", 1))
    editable = set(spec.get("editable") or files.keys())
    local_mods = {
        p.replace("\\", "/").split("/", 1)[0].removesuffix(".py")
        for p in files
    }
    for rel, src in files.items():
        if rel in editable and rel.endswith(".py"):
            ast_err = check_python_ast(
                src,
                extra_blocked_modules=spec.get("forbidden_modules", ()),
                extra_blocked_calls=spec.get("forbidden_calls", ()),
                extra_allowed_modules=local_mods,
            )
            if ast_err:
                return {"ok": False, "passed": 0, "total": total, "error": f"{rel}: {ast_err}"}
    with tempfile.TemporaryDirectory() as tmp:
        for rel, src in files.items():
            dest = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(src)
        raw_harness = spec["hidden_harness"]
        nonce = secrets.token_hex(12) if "print(json.dumps(" in raw_harness else None
        patched_harness = raw_harness.replace("print(json.dumps(", "_mb_print(_mb_auth(") if nonce else raw_harness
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
            f"        resource.setrlimit(resource.RLIMIT_CPU, ({int(timeout)}, {int(timeout)}))\n"
            "        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))\n"
            "    except Exception:\n"
            "        pass\n"
            + _PY_AUDIT_HOOK_CODE
            + "    del _mb_os\n"
            f"    _mb_sys.path.insert(0, {tmp!r})\n"
            "    try:\n"
            f"        exec(compile({patched_harness!r}, '<ml_harness>', 'exec'), {{'__name__': '__main__', '_mb_auth': _mb_auth, '_mb_print': _mb_print}})\n"
            "    except BaseException as _mb_exc:\n"
            "        if not _mb_emitted[0]:\n"
            f"            _mb_print(_mb_auth({{'ok': False, 'passed': 0, 'total': {total}, 'error': f'{{type(_mb_exc).__name__}}: {{_mb_exc}}'}}))\n"
            "_mb_main()\n"
        )
        run_env = _clean_env({"PYTHONDONTWRITEBYTECODE": "1", **({"MB_VERDICT_NONCE": nonce} if nonce else {})})
        try:
            proc = _run_isolated(
                [sys.executable, "-I", "-c", harness],
                timeout=timeout + 1.0, cwd=tmp,
                env=run_env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "error": "ml eval timeout"}
        if proc.returncode != 0:
            msg = " | ".join((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[-4:])[:340]
            return {"ok": False, "passed": 0, "total": total, "error": msg}
        return _parse_json_last_line(proc.stdout, total, "malformed ml eval output", nonce=nonce)


_SQL_OPT_FORBIDDEN_RE = re.compile(
    r"\b(ATTACH|DETACH|PRAGMA|LOAD_EXTENSION|VACUUM|INSERT|UPDATE|DELETE|DROP|ALTER|REPLACE|TRIGGER|VIEW|TABLE|SAVEPOINT|RELEASE|ROLLBACK|COMMIT|BEGIN|ANALYZE)\b",
    re.IGNORECASE,
)


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split SQL text on semicolons outside string literals and comments."""
    stmts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql_text)
    in_sq = False
    in_dq = False
    while i < n:
        ch = sql_text[i]
        nxt = sql_text[i + 1] if i + 1 < n else ""
        if in_sq:
            buf.append(ch)
            if ch == "'" and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            buf.append(ch)
            if ch == '"' and nxt == '"':
                buf.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == "-" and nxt == "-":
            while i < n and sql_text[i] != "\n":
                i += 1
            buf.append(" ")
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql_text[i] == "*" and sql_text[i + 1] == "/"):
                i += 1
            i += 2
            buf.append(" ")
            continue
        if ch == "'":
            in_sq = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_dq = True
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def check_sql_opt_safety(sql_text: str, max_indexes: int = 2) -> str | None:
    """Allow only <= max_indexes CREATE [UNIQUE] INDEX statements plus one final SELECT/WITH query."""
    from .code_exec import MAX_SQL_BYTES, _strip_sql_literals_and_comments

    if not sql_text or not sql_text.strip():
        return "empty SQL"
    if len(sql_text.encode("utf-8")) > MAX_SQL_BYTES:
        return f"oversized SQL (>{MAX_SQL_BYTES} bytes)"
    stmts = _split_sql_statements(sql_text)
    if not stmts:
        return "no SQL statements found"
    idx_cnt = 0
    sel_cnt = 0
    for st in stmts:
        cleaned = _strip_sql_literals_and_comments(st).strip()
        if not cleaned:
            continue
        m_bad = _SQL_OPT_FORBIDDEN_RE.search(cleaned)
        if m_bad:
            return f"blocked SQL keyword: {m_bad.group(1).upper()}"
        if re.match(r"^CREATE\s+(?:UNIQUE\s+)?INDEX\b", cleaned, re.IGNORECASE):
            if sel_cnt > 0:
                return "CREATE INDEX must appear before the final SELECT query"
            idx_cnt += 1
            if idx_cnt > max_indexes:
                return f"too many indexes ({idx_cnt} > max {max_indexes})"
        elif re.match(r"^(?:WITH|SELECT)\b", cleaned, re.IGNORECASE):
            sel_cnt += 1
            if sel_cnt > 1:
                return "provide exactly one final SELECT/WITH query"
        else:
            return f"unsupported SQL statement: {cleaned[:48]}"
    if sel_cnt != 1:
        return "must include exactly one final SELECT/WITH query"
    return None


def eval_sql_opt(spec: dict, files: dict[str, str], *, timeout: float = 8.0) -> dict:
    """Evaluate a SQLite query + index optimization workspace in an isolated python3 -I subprocess."""
    total = int(spec.get("total_tests", 1))
    sol_file = spec.get("solution_file", "solution.sql")
    sql_src = files.get(sol_file, "")
    err = check_sql_opt_safety(sql_src, max_indexes=int(spec.get("max_indexes", 2)))
    if err:
        return {"ok": False, "passed": 0, "total": total, "score": 0.0, "error": f"{sol_file}: {err}"}

    with tempfile.TemporaryDirectory() as tmp:
        for rel, src in files.items():
            dest = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(src)
        raw_harness = spec["hidden_harness"]
        nonce = secrets.token_hex(12) if "print(json.dumps(" in raw_harness else None
        patched_harness = raw_harness.replace("print(json.dumps(", "_mb_print(_mb_auth(") if nonce else raw_harness
        harness = (
            "def _mb_main():\n"
            "    import json as _mb_json, os as _mb_os, sys as _mb_sys\n"
            "    _mb_nonce = _mb_os.environ.pop('MB_VERDICT_NONCE', '')\n"
            "    _mb_exit = _mb_os._exit\n"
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
            f"        resource.setrlimit(resource.RLIMIT_CPU, ({int(timeout)}, {int(timeout)}))\n"
            "        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))\n"
            "    except Exception:\n"
            "        pass\n"
            f"    _mb_sys.path.insert(0, {tmp!r})\n"
            "    try:\n"
            f"        exec(compile({patched_harness!r}, '<sql_opt_harness>', 'exec'), {{'__name__': '__main__', '_mb_auth': _mb_auth, '_mb_print': _mb_print}})\n"
            "    except BaseException as _mb_exc:\n"
            "        if not _mb_emitted[0]:\n"
            f"            _mb_print(_mb_auth({{'ok': False, 'score': 0.0, 'passed': 0, 'total': {total}, 'error': f'{{type(_mb_exc).__name__}}: {{_mb_exc}}'}}))\n"
            "_mb_main()\n"
        )
        run_env = _clean_env({"PYTHONDONTWRITEBYTECODE": "1", **({"MB_VERDICT_NONCE": nonce} if nonce else {})})
        try:
            proc = _run_isolated(
                [sys.executable, "-I", "-c", harness],
                timeout=timeout + 1.0, cwd=tmp, env=run_env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "score": 0.0, "error": "sql eval timeout"}
        if proc.returncode != 0:
            msg = " | ".join((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[-4:])[:340]
            return {"ok": False, "passed": 0, "total": total, "score": 0.0, "error": msg}
        return _parse_json_last_line(proc.stdout, total, "malformed sql eval output", nonce=nonce)
