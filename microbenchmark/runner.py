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

from .cases import check_prose, diagnose, diagnose_tool_calls, digest, dump, grade, strict_json
from .code_exec import evaluate_code, extract_code_block
from .comprehensive import check_rubric_ext
from .dataset import load_manifest, read
from .horizon import Episode
from .repair import RepairEpisode

TRANSIENT_HTTP_STATUS = {429, 502, 503}
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def turn_seed(seed, turn):
    if turn == 0:
        return seed
    return int(digest([seed, turn])[:8], 16) & 0x7FFFFFFF


def http_client(base_url, model, temperature, timeout, extra=None, retries=2, backoff=0.05):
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

    def complete(messages, tools, seed, cap):
        body = dict(model=model, messages=messages, temperature=temperature,
                    seed=seed, stream=False, **extra)
        if cap is not None:
            body["max_tokens"] = cap
        if tools:
            body["tools"] = tools
        payload = dump(body).encode()
        for attempt in range(retries + 1):
            req = urllib.request.Request(endpoint, data=payload, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    obj = json.load(response)
                break
            except urllib.error.HTTPError as error:
                detail = error.read(350).decode(errors="replace")
                if error.code in TRANSIENT_HTTP_STATUS and attempt < retries:
                    time.sleep(backoff * (2 ** attempt))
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
    if "turns" in case:
        episode = RepairEpisode(case) if case["kind"] == "repair" else Episode(case)
    messages, steps = [], []
    turns = 2 if is_tool_recovery else (len(chain_steps) if is_tool_chain else case.get("turns", 1))
    row = {k: case[k] for k in ("id", "pair", "variant", "family", "domain", "route", "split", "kind")}
    if "category" in case:
        row["category"] = case["category"]
    if "tier" in case:
        row["tier"] = case["tier"]
    row.update(sample_seed=seed, turns=turns, steps=steps, cutoff=False, error=None)
    cap = None if no_cap else (max_tokens or case["cap"])
    exec_kinds = ("code_exec", "sql_exec", "regex_exec", "repo_exec")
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
            if task["kind"] in exec_kinds:
                if allow_exec and reason != "length":
                    exec_info = evaluate_code(task, text)
                    diag = {k: exec_info[k] for k in ("ok", "format_ok", "content_ok")}
                else:
                    _, strict = extract_code_block(text)
                    diag = {"ok": False, "format_ok": strict, "content_ok": False}
                    exec_info = {"skipped": not allow_exec, "passed": 0, "total": 0,
                                 "error": "length" if reason == "length" else "exec_disabled"}
            else:
                diag = diagnose(task, text, calls)
                if reason == "length":
                    diag["ok"] = False
                    diag["content_ok"] = False
            ok = bool(diag["ok"])
            step = dict(user=prompt, answer=text, calls=calls, finish=reason, ok=ok,
                        format_ok=bool(diag["format_ok"]), content_ok=bool(diag["content_ok"]),
                        sec=round(time.monotonic()-t0, 5), usage=usage, seed=req_seed)
            if exec_info is not None:
                step["exec"] = exec_info
            tm = diagnose_tool_calls(task, calls, tools=case.get("tools"))
            if tm is not None:
                step["tool_metrics"] = tm
            if task["kind"] == "rubric":
                step["checks"] = check_prose(task, text)
            elif task["kind"] == "rubric_ext":
                step["checks"] = check_rubric_ext(task, text)
            if judge is not None and task["kind"] in ("rubric", "rubric_ext") and reason != "length":
                try:
                    step["judge"] = judge(prompt, text)
                except Exception as jexc:
                    step["judge"] = {"pass": False, "score": 0.0, "reason": f"judge_error: {jexc}"[:120]}
            if task["kind"] == "batch":
                row.update(batch_metrics(task, text))
            if episode:
                step["disturbance"] = episode.fault
                step["expected"] = target
                episode.commit(text if not calls and reason != "length" else "")
                messages.append({"role": "assistant", "content": text})
            steps.append(step)
            if reason == "length":
                row["cutoff"] = True
                break
            if is_tool_recovery and i == 0 and not calls:
                break
            if is_tool_chain and task["kind"] in ("tool", "multi_tool") and not calls:
                break
        except (OSError, http.client.HTTPException, RuntimeError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:500]
            break
    row["ok"] = len(steps) == turns and all(step["ok"] for step in steps)
    row["format_ok"] = len(steps) == turns and all(step["format_ok"] for step in steps)
    row["content_ok"] = len(steps) == turns and all(step["content_ok"] for step in steps)
    row["step_accuracy"] = sum(step["ok"] for step in steps)/turns
    row["first_failure"] = next((i+1 for i, step in enumerate(steps) if not step["ok"]), None)
    if episode:
        row["completion"] = episode.completion()
    row["wall_s"] = round(time.monotonic()-start, 5)
    return row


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
    if not allow_errors and any(r["error"] for r in runs.values()):
        raise ValueError("transport or API errors present; resume to retry before scoring")
    return runs


def run(manifest, output, label, base_url, model, seeds=None, workers=4, temperature=1.0,
        timeout=120, max_tokens=None, extra=None, resume=False, minutes=None,
        allow_exec=False, judge_url=None, judge_model=None, no_cap=False):
    if no_cap and max_tokens is not None:
        raise ValueError("cannot combine no_cap with max_tokens")
    seeds = list(DEFAULT_SEEDS) if seeds is None else list(seeds)
    cases = load_manifest(manifest)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("provide unique sampling seeds")
    allow_exec = bool(allow_exec or os.environ.get("OPENCAST_BENCH_EXEC") == "1")
    complete = http_client(base_url, model, temperature, timeout, extra)
    judge = judge_client(judge_url, judge_model, timeout) if judge_url and judge_model else None
    config = dict(manifest=digest(cases), seeds=seeds, temperature=temperature,
                  max_tokens=max_tokens, extra=extra or {}, model=model, label=label,
                  total=len(cases)*len(seeds), version=1)
    if no_cap:
        config["no_cap"] = True
    if allow_exec:
        config["allow_exec"] = True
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
