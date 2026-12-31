"""OpenAI-compatible chat runner. No model-generated programs or tool calls are executed."""
import concurrent.futures as cf
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

from .agent_harness import run_agent_repo
from .cases import check_prose, diagnose, diagnose_tool_calls, digest, dump, grade, grade_dag_tool_turn, strict_json
from .code_exec import evaluate_code, extract_code_block
from .comprehensive import check_rubric_ext
from .dataset import load_manifest, read
from .horizon import Episode
from .loop_guard import LoopGuard
from .repair import RepairEpisode

TRANSIENT_HTTP_STATUS = {429, 502, 503}
DEFAULT_SEEDS = (42, 43)


def turn_seed(seed, turn):
    if turn == 0:
        return seed
    return int(digest([seed, turn])[:8], 16) & 0x7FFFFFFF


def _consume_sse_or_json(response, use_loop_guard=True):
    """Consume an OpenAI SSE stream (with optional LoopGuard abort) or fallback to JSON."""
    ctype = (response.headers.get("Content-Type") or "").lower()
    if "text/event-stream" not in ctype:
        raw = response.read()
        txt = raw.decode("utf-8", errors="replace").lstrip()
        if txt.startswith("{"):
            obj = json.loads(txt)
            choice = obj["choices"][0]
            msg = choice["message"]
            reason = choice.get("finish_reason")
            if reason not in ("stop", "length", "tool_calls"):
                raise ValueError(f"unexpected finish_reason {reason!r}")
            if msg.get("content") is not None and not isinstance(msg["content"], str):
                raise ValueError("non-text assistant message")
            return msg, reason, obj.get("usage") or {}
        lines = txt.splitlines()
    else:
        lines = None

    guard = LoopGuard() if use_loop_guard else None
    content_parts = []
    reasoning_parts = []
    tc_map = {}
    finish_reason = None
    usage = {}

    def process_line(raw_line):
        nonlocal finish_reason, usage
        s = raw_line.strip()
        if not s or s.startswith(":") or not s.startswith("data:"):
            return None
        payload = s[5:].strip()
        if payload == "[DONE]":
            return "DONE"
        chunk = json.loads(payload)
        if chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            return None
        ch0 = choices[0]
        if ch0.get("finish_reason"):
            finish_reason = ch0["finish_reason"]
        delta = ch0.get("delta") or {}
        r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
        c_tok = delta.get("content") or ""
        if r_tok:
            reasoning_parts.append(r_tok)
            if guard is not None:
                hit = guard.feed(r_tok)
                if hit:
                    return f"LOOP:{hit}"
        if c_tok:
            content_parts.append(c_tok)
            if guard is not None:
                hit = guard.feed(c_tok)
                if hit:
                    return f"LOOP:{hit}"
        for tc in delta.get("tool_calls") or ():
            idx = tc.get("index", 0)
            entry = tc_map.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                entry["id"] = tc["id"]
            if tc.get("type"):
                entry["type"] = tc["type"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                entry["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                entry["function"]["arguments"] += fn["arguments"]
                if guard is not None:
                    hit = guard.feed(fn["arguments"])
                    if hit:
                        return f"LOOP:{hit}"
        return None

    loop_hit = None
    if lines is not None:
        for ln in lines:
            st = process_line(ln)
            if st == "DONE":
                break
            if st and st.startswith("LOOP:"):
                loop_hit = st[5:]
                break
    else:
        for raw_b in response:
            st = process_line(raw_b.decode("utf-8", errors="replace"))
            if st == "DONE":
                break
            if st and st.startswith("LOOP:"):
                loop_hit = st[5:]
                break

    msg = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tc_map:
        msg["tool_calls"] = [tc_map[k] for k in sorted(tc_map)]
    if loop_hit:
        msg["_loop_guard"] = loop_hit
        if "completion_tokens" not in usage:
            n_chars = len(msg["content"]) + len(msg.get("reasoning_content") or "")
            usage["completion_tokens"] = max(1, (n_chars + 3) // 4)
            usage["completion_tokens_estimated"] = True
        return msg, "loop_guard", usage
    reason = finish_reason or ("tool_calls" if tc_map else "stop")
    if reason not in ("stop", "length", "tool_calls"):
        raise ValueError(f"unexpected finish_reason {reason!r}")
    return msg, reason, usage


def http_client(base_url, model, temperature, timeout, extra=None, retries=2, backoff=0.05, loop_guard=False):
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("base_url must use http or https scheme with a host")
    if retries < 0:
        raise ValueError("retries must be non-negative")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENCAST_BENCH_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENCAST_BENCH_KEY"]
    extra = extra or {}
    if not isinstance(extra, dict) or set(extra) & {
        "messages", "model", "tools", "max_tokens", "temperature", "seed", "stream", "n", "tool_choice"
    }:
        raise ValueError("extra must be a JSON object without reserved request keys")

    stream_opts_ok = {"enabled": True}

    def complete(messages, tools, seed, cap):
        body = dict(model=model, messages=messages, temperature=temperature,
                    seed=seed, stream=bool(loop_guard), **extra)
        if loop_guard and stream_opts_ok["enabled"] and "stream_options" not in extra:
            body["stream_options"] = {"include_usage": True}
        if cap is not None:
            body["max_tokens"] = cap
        if tools:
            body["tools"] = [
                t if isinstance(t, dict) and t.get("type") == "function" and "function" in t
                else {"type": "function", "function": t}
                for t in tools
            ]
        payload = dump(body).encode()
        attempt = 0
        while True:
            req = urllib.request.Request(endpoint, data=payload, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    if loop_guard:
                        return _consume_sse_or_json(response, use_loop_guard=True)
                    obj = json.load(response)
                break
            except urllib.error.HTTPError as error:
                detail = error.read(350).decode(errors="replace")
                if (
                    loop_guard
                    and "stream_options" in body
                    and error.code in (400, 422)
                    and "stream_options" in detail.lower()
                ):
                    # Graceful fallback for minimal OpenAI-compatible servers that reject stream_options.
                    stream_opts_ok["enabled"] = False
                    body.pop("stream_options", None)
                    payload = dump(body).encode()
                    continue
                if error.code in TRANSIENT_HTTP_STATUS and attempt < retries:
                    time.sleep(backoff * (2 ** attempt))
                    attempt += 1
                    continue
                raise RuntimeError(f"HTTP {error.code}: {detail}") from error
        choice = obj["choices"][0]
        msg = choice["message"]
        reason = choice.get("finish_reason")
        if reason not in ("stop", "length", "tool_calls"):
            raise ValueError(f"unexpected finish_reason {reason!r}")
        if msg.get("content") is not None and not isinstance(msg["content"], str):
            raise ValueError("non-text assistant message")
        return msg, reason, obj.get("usage") or {}
    return complete


def final_text(content):
    # Some servers return a reasoning field, others include a think prefix.
    if "</think>" in content:
        return content.rsplit("</think>", 1)[1].strip()
    if content.lstrip().startswith("<think>"):
        return ""
    return content.strip()


def batch_metrics(case, text):
    try:
        answer = strict_json(text)
    except (ValueError, RecursionError):
        answer = []
    if not isinstance(answer, list):
        answer = []
    gold = case["gold"]
    hits = [int(type(v) is int and v == g) for v, g in zip(answer, gold)]
    hits.extend([0]*(len(gold)-len(hits)))
    third = max(1, len(gold)//3)
    return dict(item_accuracy=sum(hits)/len(gold), first_items=sum(hits[:third])/third,
                last_items=sum(hits[-third:])/third, output_items=len(answer), expected_items=len(gold))


def judge_client(base_url, model, timeout=60):
    """Optional OpenAI-compatible semantic quality judge for rubric/prose tasks."""
    complete = http_client(base_url, model, temperature=0.0, timeout=timeout)

    def score(task_prompt, answer):
        rubric_prompt = (
            "You are a strict blind evaluator. Rate whether the candidate answer faithfully, "
            "clearly, and accurately satisfies the task without fluff, hallucination, or repetition.\n"
            f"Task:\n{task_prompt}\n\nCandidate:\n{answer}\n\n"
            'Respond ONLY with JSON: {"pass": true|false, "score": 0.0..1.0, "reason": "short"}'
        )
        msg, reason, _ = complete([{"role": "user", "content": rubric_prompt}], None, 42, 128)
        if reason == "length":
            return {"pass": False, "score": 0.0, "reason": "judge_cutoff"}
        obj = strict_json(final_text(msg.get("content") or ""))
        return {"pass": bool(obj["pass"]), "score": float(obj["score"]), "reason": str(obj.get("reason", ""))[:160]}

    return score


def rollout(case, seed, complete, max_tokens=None, allow_exec=False, judge=None, no_cap=False):
    start = time.monotonic()
    episode = None
    is_tool_recovery = case["kind"] == "tool_recovery"
    is_tool_chain = case["kind"] == "tool_chain"
    chain_steps = case["gold"]["steps"] if is_tool_chain else None
    is_dag_chain = bool(is_tool_chain and any("deps" in cs for cs in chain_steps))
    dag_completed = set()
    dag_ok_completed = set()
    prev_dag_responses = None
    if "turns" in case:
        episode = RepairEpisode(case) if case["kind"] == "repair" else Episode(case)
    messages, steps = [], []
    turns = 2 if is_tool_recovery else (len(chain_steps) if is_tool_chain else case.get("turns", 1))
    row = {k: case[k] for k in ("id", "pair", "variant", "family", "domain", "route", "split", "kind")}
    if "category" in case:
        row["category"] = case["category"]
    if "tier" in case:
        row["tier"] = case["tier"]
    if "language" in case:
        row["language"] = case["language"]
    cap = None if no_cap else (max_tokens or case["cap"])
    if case["kind"] == "agent_repo":
        res = run_agent_repo(case, seed, complete, turn_seed, final_text, cap, allow_exec=allow_exec)
        row.update(sample_seed=seed, **res, wall_s=round(time.monotonic() - start, 5))
        return row
    row.update(sample_seed=seed, turns=turns, steps=steps, cutoff=False, error=None)
    exec_kinds = ("code_exec", "sql_exec", "regex_exec", "repo_exec",
                  "cpp_exec", "rust_exec", "go_exec", "ts_exec", "kernel_bench", "ml_eval")
    for i in range(turns):
        if episode:
            prompt, target = episode.next()
            task = dict(kind="json", gold=target)
            messages.append({"role": "user", "content": prompt})
        elif is_tool_recovery:
            if i == 0:
                prompt = case["prompt"]
                task = dict(kind="tool", gold=case["gold"]["turn1"])
                messages.append({"role": "user", "content": prompt})
            else:
                prompt = dump(case["gold"]["tool_response"])
                task = dict(kind="tool", gold=case["gold"]["turn2"])
                call_id = (steps[-1]["calls"][0].get("id") if steps[-1]["calls"] else None) or "call_0"
                messages.append({"role": "assistant", "content": steps[-1]["answer"] or None,
                                 "tool_calls": steps[-1]["calls"]})
                messages.append({"role": "tool", "tool_call_id": call_id, "content": prompt})
        elif is_dag_chain:
            if len(dag_completed) == len(chain_steps):
                break
            task = dict(kind="tool_chain_dag", tools=case.get("tools"))
            if i == 0:
                prompt = case["prompt"]
                messages.append({"role": "user", "content": prompt})
            else:
                prev_calls = steps[-1]["calls"]
                messages.append({"role": "assistant", "content": steps[-1]["answer"] or None,
                                 "tool_calls": prev_calls})
                if prev_calls and prev_dag_responses:
                    raw_resps = []
                    for ci, (pc, resp_obj) in enumerate(zip(prev_calls, prev_dag_responses)):
                        cid = pc.get("id") or f"call_{i - 1}_{ci}"
                        resp_str = resp_obj if isinstance(resp_obj, str) else dump(resp_obj)
                        messages.append({"role": "tool", "tool_call_id": cid, "content": resp_str})
                        raw_resps.append(resp_obj)
                    if len(raw_resps) == 1:
                        prompt = raw_resps[0] if isinstance(raw_resps[0], str) else dump(raw_resps[0])
                    else:
                        prompt = dump(raw_resps)
                else:
                    prompt = dump({"error": "missing_tool_call"})
                    messages.append({"role": "user", "content": prompt})
        elif is_tool_chain:
            cs = chain_steps[i]
            expect = cs["expect"]
            t_kind = cs.get("kind") or ("multi_tool" if isinstance(expect, list) else "tool")
            task = dict(kind=t_kind, gold=expect, tools=case.get("tools"))
            if i == 0:
                prompt = case["prompt"]
                messages.append({"role": "user", "content": prompt})
            else:
                prev_calls = steps[-1]["calls"]
                prev_resp = chain_steps[i - 1]["response"]
                prompt = prev_resp if isinstance(prev_resp, str) else dump(prev_resp)
                messages.append({"role": "assistant", "content": steps[-1]["answer"] or None,
                                 "tool_calls": prev_calls})
                if prev_calls:
                    for ci, pc in enumerate(prev_calls):
                        cid = pc.get("id") or f"call_{i - 1}_{ci}"
                        messages.append({"role": "tool", "tool_call_id": cid, "content": prompt})
                else:
                    messages.append({"role": "user", "content": prompt})
        else:
            prompt, task = case["prompt"], case
            if case.get("images"):
                content = [{"type": "text", "text": prompt}] + [
                    {"type": "image_url", "image_url": {"url": u}} for u in case["images"]
                ]
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "user", "content": prompt})
        t0 = time.monotonic()
        try:
            req_seed = turn_seed(seed, i)
            msg, reason, usage = complete(messages, case.get("tools"), req_seed, cap)
            text = final_text(msg.get("content") or "")
            calls = msg.get("tool_calls") or []
            exec_info = None
            tm = None
            is_cut = reason in ("length", "loop_guard")
            if is_dag_chain:
                diag, call_matches, tm = grade_dag_tool_turn(
                    chain_steps, dag_completed, text, calls,
                    tools=case.get("tools"), strict_no_text=bool(case.get("strict_no_text")),
                )
                if is_cut:
                    diag["ok"] = False
                    diag["content_ok"] = False
                else:
                    prev_dag_responses = []
                    for m in call_matches:
                        if m is not None:
                            dag_completed.add(m)
                            if diag["ok"]:
                                dag_ok_completed.add(m)
                            prev_dag_responses.append(chain_steps[m]["response"])
                        else:
                            prev_dag_responses.append({"error": "invalid_or_unready_tool_call"})
            elif task["kind"] in exec_kinds:
                if allow_exec and not is_cut:
                    exec_info = evaluate_code(task, text)
                    diag = {k: exec_info[k] for k in ("ok", "format_ok", "content_ok")}
                    exec_err = str(exec_info.get("error") or "")
                    if exec_err.startswith(("toolchain_missing:", "toolchain_unsupported:")):
                        row["error"] = exec_err[:500]
                else:
                    _, strict = extract_code_block(text)
                    diag = {"ok": False, "format_ok": strict, "content_ok": False}
                    exec_info = {"skipped": not allow_exec, "passed": 0, "total": 0,
                                 "error": reason if is_cut else "exec_disabled"}
            else:
                diag = diagnose(task, text, calls)
                if is_cut:
                    diag["ok"] = False
                    diag["content_ok"] = False
            ok = bool(diag["ok"])
            step = dict(user=prompt, answer=text, calls=calls, finish=reason, ok=ok,
                        format_ok=bool(diag["format_ok"]), content_ok=bool(diag["content_ok"]),
                        sec=round(time.monotonic()-t0, 5), usage=usage, seed=req_seed)
            if msg.get("_loop_guard"):
                step["loop_guard"] = msg["_loop_guard"]
            if exec_info is not None:
                step["exec"] = exec_info
            if not is_dag_chain:
                tm = diagnose_tool_calls(task, calls, tools=case.get("tools"))
            if tm is not None:
                step["tool_metrics"] = tm
            if task["kind"] == "rubric":
                step["checks"] = check_prose(task, text)
            elif task["kind"] == "rubric_ext":
                step["checks"] = check_rubric_ext(task, text)
            if judge is not None and task["kind"] in ("rubric", "rubric_ext") and not is_cut:
                try:
                    step["judge"] = judge(prompt, text)
                except Exception as jexc:
                    step["judge"] = {"pass": False, "score": 0.0, "reason": f"judge_error: {jexc}"[:120]}
            if task["kind"] == "batch":
                row.update(batch_metrics(task, text))
            if episode:
                step["disturbance"] = episode.fault
                step["expected"] = target
                episode.commit(text if not calls and not is_cut else "")
                messages.append({"role": "assistant", "content": text})
            steps.append(step)
            if is_cut:
                row["cutoff"] = True
                break
            if is_tool_recovery and i == 0 and not calls:
                break
            if is_dag_chain:
                if not calls or len(dag_completed) == len(chain_steps):
                    break
            elif is_tool_chain and task["kind"] in ("tool", "multi_tool") and not calls:
                break
        except (OSError, http.client.HTTPException, RuntimeError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:500]
            break
    if is_dag_chain:
        all_done = len(dag_completed) == len(chain_steps) and not row["cutoff"] and row["error"] is None
        row["ok"] = all_done and all(step["ok"] for step in steps)
        row["format_ok"] = all_done and all(step["format_ok"] for step in steps)
        row["content_ok"] = all_done and all(step["content_ok"] for step in steps)
        row["step_accuracy"] = len(dag_ok_completed) / turns
    else:
        row["ok"] = len(steps) == turns and all(step["ok"] for step in steps)
        row["format_ok"] = len(steps) == turns and all(step["format_ok"] for step in steps)
        row["content_ok"] = len(steps) == turns and all(step["content_ok"] for step in steps)
        row["step_accuracy"] = sum(step["ok"] for step in steps)/turns
    row["first_failure"] = next((i+1 for i, step in enumerate(steps) if not step["ok"]), None)
    if case.get("scoring") == "points" or (isinstance(case.get("spec"), dict) and case["spec"].get("scoring") == "points"):
        sc_val = 0.0
        if not row["cutoff"] and row["error"] is None and steps:
            ex = steps[-1].get("exec")
            if isinstance(ex, dict) and isinstance(ex.get("score"), (int, float)) and not isinstance(ex.get("score"), bool):
                raw_sc = float(ex["score"])
                if raw_sc == raw_sc:
                    sc_val = round(max(0.0, min(100.0, raw_sc)), 2)
        row["score"] = sc_val
    elif steps:
        ex = steps[-1].get("exec")
        if not row["cutoff"] and row["error"] is None and isinstance(ex, dict) and isinstance(ex.get("score"), (int, float)) and not isinstance(ex.get("score"), bool):
            raw_sc = float(ex["score"])
            if raw_sc == raw_sc:
                row["score"] = round(max(0.0, min(100.0, raw_sc)), 2)
    if episode:
        row["completion"] = episode.completion()
    row["wall_s"] = round(time.monotonic()-start, 5)
    return row


_REFUSAL_ERROR_PATTERNS = (
    "content safety filter",
    "content_filter",
    "safety filter",
    "blocked by gemini's filters",
    "blocked by content",
    "content_management_policy",
    "prohibited_content",
    "model refused",
)


def is_refusal_row(row):
    """Return True when a task episode was refused by the model or blocked by a provider safety filter."""
    if row.get("refused"):
        return True
    for s in row.get("steps") or ():
        if str(s.get("finish") or "").lower() in ("content_filter", "safety", "refusal", "recitation"):
            return True
    err = str(row.get("error") or "").lower()
    return bool(err) and any(p in err for p in _REFUSAL_ERROR_PATTERNS)


def load_runs(path, allow_errors=False):
    runs = {}
    for row in read(path):
        k = (row["id"], row["sample_seed"])
        if k in runs and not runs[k]["error"]:
            raise ValueError(f"duplicate result {k}")
        runs[k] = row
    if not runs:
        raise ValueError("empty run")
    if len({r["run_id"] for r in runs.values()}) != 1:
        raise ValueError("mixed run settings")
    if not allow_errors and any(r["error"] and not is_refusal_row(r) for r in runs.values()):
        raise ValueError("transport or API errors present; resume to retry before scoring")
    return runs


def run(manifest, output, label, base_url, model, seeds=None, workers=4, temperature=1.0,
        timeout=120, max_tokens=None, extra=None, resume=False, minutes=None,
        allow_exec=False, judge_url=None, judge_model=None, no_cap=False, loop_guard=True):
    if no_cap and max_tokens is not None:
        raise ValueError("cannot combine no_cap with max_tokens")
    seeds = list(DEFAULT_SEEDS) if seeds is None else list(seeds)
    cases = load_manifest(manifest)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("provide unique sampling seeds")
    allow_exec = bool(allow_exec or os.environ.get("OPENCAST_BENCH_EXEC") == "1")
    if allow_exec:
        from .polyglot_exec import preflight_toolchains
        preflight_toolchains(cases)
    complete = http_client(base_url, model, temperature, timeout, extra, loop_guard=loop_guard)
    judge = judge_client(judge_url, judge_model, timeout) if judge_url and judge_model else None
    config = dict(manifest=digest(cases), seeds=seeds, temperature=temperature,
                  max_tokens=max_tokens, extra=extra or {}, model=model, label=label,
                  total=len(cases)*len(seeds), version=1)
    if no_cap:
        config["no_cap"] = True
    if allow_exec:
        config["allow_exec"] = True
    if not loop_guard:
        config["loop_guard"] = False
    if judge_url and judge_model:
        config["judge_model"] = judge_model
    run_id = digest(config)
    start = time.monotonic()
    failures = 0
    first_error = None
    with open(output, "a+" if resume else "x", encoding="utf-8") as f:
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OSError(f"output file is locked by another run: {output}") from exc
        prior = {}
        if resume and os.path.getsize(output):
            prior = load_runs(output, allow_errors=True)
            if any(r["run_id"] != run_id for r in prior.values()):
                raise ValueError("resume requires the same manifest, label, model and decoding settings")
        f.seek(0, os.SEEK_END)
        jobs = ((c, seed) for seed in seeds for c in cases
                if (c["id"], seed) not in prior or prior[(c["id"], seed)]["error"])
        done = sum(not r["error"] for r in prior.values())
        initial_done = done
        with cf.ThreadPoolExecutor(workers) as pool:
            pending = set()
            aborted = False
            while True:
                while not aborted and len(pending) < workers and (minutes is None or time.monotonic()-start < minutes*60):
                    item = next(jobs, None)
                    if item is None:
                        break
                    pending.add(pool.submit(rollout, *item, complete, max_tokens, allow_exec, judge, no_cap))
                if not pending:
                    break
                finished, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for future in finished:
                    row = future.result()
                    row.update(run_id=run_id, config=config)
                    f.write(dump(row) + "\n")
                    f.flush()
                    if row["error"]:
                        failures += 1
                        first_error = first_error or row["error"]
                    else:
                        done += 1
                if not aborted and failures >= workers and done == initial_done:
                    aborted = True
                    remaining = set()
                    for future in pending:
                        if not future.cancel():
                            remaining.add(future)
                    pending = remaining
    return dict(first_error=first_error, done=done, total=config["total"], failed=failures, wall_s=round(time.monotonic()-start, 3),
                complete=done == config["total"])
