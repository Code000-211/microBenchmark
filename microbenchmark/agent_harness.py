"""Zero-dependency mini-swe-agent-style iterative workspace harness (`agent_repo`).

Gives the model a tight linear multi-turn tool loop with 4 safe scoped tools:
  - `list_files()`
  - `read_file(path)`
  - `write_file(path, content)`
  - `run_check()`   (compiles & runs visible tests / sanitizers / benchmark)
  - `submit()`      (finishes editing and triggers hidden grading tests)

Supports C++20 (ASan/UBSan & -O3 kernel benchmarks), Rust (`rustc -D warnings`),
Go (`go test -race`), TypeScript (`node`), and Python (`python3 -I`).
"""
import json
import os
import subprocess
import sys
import tempfile
import time

from .cases import dump, strict_json
from .code_exec import check_python_ast
from .polyglot_exec import (
    _clean_env,
    check_cpp_safety,
    check_go_safety,
    check_rust_safety,
    check_sql_opt_safety,
    check_ts_safety,
    eval_cpp,
    eval_go,
    eval_kernel_bench,
    eval_ml_repo,
    eval_rust,
    eval_sql_opt,
    eval_ts,
)

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files currently in the workspace (and whether each is editable).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full contents of a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Replace the full contents of an editable file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_check",
            "description": "Build and run the visible check/sanitizer/benchmark suite on the current workspace.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Finish editing and submit the current workspace for final hidden evaluation.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def _norm_rel(path: str) -> str | None:
    if not isinstance(path, str):
        return None
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm.startswith("/") or ".." in norm.split("/"):
        return None
    return norm


def _check_file_safety(lang: str, content: str, spec: dict) -> str | None:
    if lang == "cpp":
        return check_cpp_safety(content)
    if lang == "rust":
        return check_rust_safety(content, forbid_unsafe=bool(spec.get("forbid_unsafe", True)))
    if lang == "go":
        return check_go_safety(content)
    if lang == "typescript":
        return check_ts_safety(content)
    if lang == "sql":
        return check_sql_opt_safety(content, max_indexes=int(spec.get("max_indexes", 2)))
    if lang == "python":
        local_mods = {
            p.replace("\\", "/").split("/", 1)[0].removesuffix(".py")
            for p in (spec.get("files") or ())
            if p.endswith(".py") or "/" in p
        }
        return check_python_ast(
            content,
            extra_blocked_modules=spec.get("forbidden_modules", ()),
            extra_blocked_calls=spec.get("forbidden_calls", ()),
            extra_allowed_modules=local_mods,
        )
    return None


def _run_workspace_eval(spec: dict, files: dict[str, str], hidden: bool) -> dict:
    """Execute either visible check (`hidden=False`) or hidden final grade (`hidden=True`)."""
    lang = spec["lang"]
    harness_key = "hidden_harness" if hidden else "visible_harness"
    harness = spec[harness_key]
    total = int(spec.get("total_tests" if hidden else "visible_tests", 1))

    if spec.get("mode") == "kernel_bench":
        if hidden:
            return eval_kernel_bench(spec, files)
        # Visible check runs both ASan correctness AND A/B speedup benchmark so agent can hillclimb!
        vis_spec = {**spec, "hidden_harness": harness, "total_tests": total}
        return eval_kernel_bench(vis_spec, files)

    if spec.get("mode") == "ml_eval":
        ev_spec = {**spec, "hidden_harness": harness, "total_tests": total}
        return eval_ml_repo(ev_spec, files)

    if lang == "cpp":
        sol_file = spec["solution_file"]
        extras = {k: v for k, v in files.items() if k != sol_file}
        return eval_cpp(
            {
                "solution_file": sol_file,
                "extra_files": extras,
                "harness": harness,
                "total_tests": total,
                "asan": spec.get("asan", True),
                "pthread": spec.get("pthread", False),
                "compile_sources": spec.get("compile_sources", ()),
            },
            files[sol_file],
        )

    if lang == "rust":
        sol_file = spec["solution_file"]
        extras = {k: v for k, v in files.items() if k != sol_file}
        return eval_rust(
            {
                "solution_file": sol_file,
                "extra_files": extras,
                "harness": harness,
                "total_tests": total,
                "forbid_unsafe": spec.get("forbid_unsafe", True),
            },
            files[sol_file],
        )

    if lang == "go":
        sol_file = spec["solution_file"]
        extras = {k: v for k, v in files.items() if k != sol_file}
        return eval_go(
            {
                "solution_file": sol_file,
                "extra_files": extras,
                "harness": harness,
                "total_tests": total,
                "race": spec.get("race", True),
            },
            files[sol_file],
        )

    if lang == "typescript":
        sol_file = spec["solution_file"]
        extras = {k: v for k, v in files.items() if k != sol_file}
        return eval_ts(
            {
                "solution_file": sol_file,
                "extra_files": extras,
                "harness": harness,
                "total_tests": total,
            },
            files[sol_file],
        )

    if lang == "sql":
        ev_spec = {**spec, "hidden_harness": harness, "total_tests": total}
        return eval_sql_opt(ev_spec, files)

    if lang == "python":
        ev_spec = {**spec, "hidden_harness": harness, "total_tests": total}
        return eval_ml_repo(ev_spec, files)

    raise ValueError(f"unsupported agent_repo lang: {lang}")


class AgentWorkspace:
    """In-memory scoped workspace backing the mini-swe-agent tool loop."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.files = dict(spec["files"])
        self.readonly = set(spec.get("readonly") or ())
        self.editable = set(spec.get("editable") or (set(self.files) - self.readonly))
        self.submitted = False
        self.checks_run = 0
        self.writes = 0

    def dispatch(self, name: str, raw_args) -> dict:
        try:
            args = strict_json(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except ValueError as exc:
            return {"ok": False, "error": f"invalid JSON args: {exc}"}
        if not isinstance(args, dict):
            return {"ok": False, "error": "arguments must be a JSON object"}

        if name == "list_files":
            return {
                "files": [
                    {"path": p, "editable": p in self.editable, "bytes": len(self.files[p].encode("utf-8"))}
                    for p in sorted(self.files)
                ]
            }
        if name == "read_file":
            rel = _norm_rel(args.get("path"))
            if not rel or rel not in self.files:
                return {"ok": False, "error": f"unknown file: {args.get('path')!r}"}
            return {"path": rel, "editable": rel in self.editable, "content": self.files[rel]}
        if name == "write_file":
            rel = _norm_rel(args.get("path"))
            content = args.get("content")
            if not rel or rel not in self.editable:
                return {"ok": False, "error": f"cannot write file: {args.get('path')!r}"}
            if not isinstance(content, str):
                return {"ok": False, "error": "content must be a string"}
            err = _check_file_safety(self.spec["lang"], content, self.spec)
            if err:
                return {"ok": False, "error": f"rejected: {err}"}
            self.files[rel] = content
            self.writes += 1
            return {"ok": True, "path": rel, "bytes": len(content.encode("utf-8"))}
        if name == "run_check":
            self.checks_run += 1
            return _run_workspace_eval(self.spec, self.files, hidden=False)
        if name == "submit":
            self.submitted = True
            return {"submitted": True}
        return {"ok": False, "error": f"unknown tool: {name}"}

    def grade_final(self) -> dict:
        return _run_workspace_eval(self.spec, self.files, hidden=True)


def run_agent_repo(case, seed, complete, turn_seed_fn, final_text_fn, cap, allow_exec=False):
    """Run a mini-swe-agent linear multi-turn loop for an `agent_repo` task."""
    spec = case["spec"]
    max_turns = int(spec.get("max_agent_turns", 8))
    if not allow_exec:
        return {
            "steps": [{
                "user": case["prompt"], "answer": "", "calls": [], "finish": "stop",
                "ok": False, "format_ok": False, "content_ok": False, "sec": 0.0,
                "usage": {}, "seed": seed,
                "exec": {"skipped": True, "passed": 0, "total": int(spec.get("total_tests", 1)), "error": "exec_disabled"},
            }],
            "ok": False, "format_ok": False, "content_ok": False, "cutoff": False,
            "error": None, "step_accuracy": 0.0, "first_failure": 1, "turns": max_turns,
        }

    ws = AgentWorkspace(spec)
    messages = [{"role": "user", "content": case["prompt"]}]
    steps = []
    cutoff = False
    error = None

    for i in range(max_turns):
        t0 = time.monotonic()
        req_seed = turn_seed_fn(seed, i)
        try:
            msg, reason, usage = complete(messages, AGENT_TOOLS, req_seed, cap)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:500]
            break
        text = final_text_fn(msg.get("content") or "")
        calls = msg.get("tool_calls") or []
        step = {
            "user": messages[-1]["content"] if isinstance(messages[-1].get("content"), str) else "",
            "answer": text,
            "calls": calls,
            "finish": reason,
            "ok": False,
            "format_ok": True,
            "content_ok": False,
            "sec": round(time.monotonic() - t0, 5),
            "usage": usage,
            "seed": req_seed,
        }
        if msg.get("_loop_guard"):
            step["loop_guard"] = msg["_loop_guard"]
        steps.append(step)
        if reason in ("length", "loop_guard"):
            cutoff = True
            break
        if not calls:
            # Allow a final text-only turn to act as implicit submission if edits were already written.
            break
        messages.append({"role": "assistant", "content": text or None, "tool_calls": calls})
        for ci, pc in enumerate(calls):
            fn = pc.get("function") or {}
            resp = ws.dispatch(fn.get("name", ""), fn.get("arguments", "{}"))
            cid = pc.get("id") or f"call_{i}_{ci}"
            messages.append({"role": "tool", "tool_call_id": cid, "content": dump(resp)})
        if ws.submitted:
            break

    if error is None and not cutoff:
        final_res = ws.grade_final()
        final_err = str(final_res.get("error") or "")
        if final_err.startswith(("toolchain_missing:", "toolchain_unsupported:")):
            error = final_err[:500]
    else:
        final_res = {
            "ok": False, "passed": 0, "total": int(spec.get("total_tests", 1)),
            "error": error or (steps[-1]["finish"] if steps else "aborted"),
        }
    final_ok = bool(final_res.get("ok"))
    raw_sc = final_res.get("score")
    has_score = (
        isinstance(raw_sc, (int, float))
        and not isinstance(raw_sc, bool)
        and raw_sc == raw_sc
    )
    if error is None and not cutoff and has_score:
        final_score = round(max(0.0, min(100.0, float(raw_sc))), 2)
    elif case.get("scoring") == "points" or spec.get("scoring") == "points":
        final_score = 0.0
    else:
        final_score = None
    if steps:
        steps[-1]["exec"] = final_res
        for s in steps:
            s["ok"] = final_ok
            s["content_ok"] = final_ok
    passed = int(final_res.get("passed", 0))
    total = max(1, int(final_res.get("total", 1)))
    out = {
        "steps": steps,
        "ok": final_ok,
        "format_ok": final_ok,
        "content_ok": final_ok,
        "cutoff": cutoff,
        "error": error,
        "step_accuracy": passed / total,
        "first_failure": None if final_ok else max(1, len(steps)),
        "turns": max_turns,
    }
    if final_score is not None:
        out["score"] = final_score
    return out
