"""Deterministic paired tasks. Only the public prompt and tool definitions go on the wire."""
import hashlib
import json
import random
import re
from collections import Counter
from itertools import combinations, permutations
from math import comb


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def strict_json(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    def finite(_):
        raise ValueError("nonfinite")

    return json.loads(text, object_pairs_hook=unique, parse_constant=finite)


def exact(prompt, answer, cap=768, **fields):
    return dict(prompt=prompt + "\nReturn only the requested JSON value. No Markdown.",
                gold=answer, cap=cap, kind="json", **fields)


def tool_case(prompt, name, args):
    props = {k: {"type": "integer" if type(v) is int else "string"} for k, v in args.items()}
    tools = [{"type": "function", "function": {
        "name": name, "description": "Perform the requested operation only if authorized.",
        "parameters": {"type": "object", "properties": props, "required": list(args),
                       "additionalProperties": False}}}]
    return dict(kind="tool", tools=tools, prompt=prompt + " If not authorized, return only HOLD.",
                gold={"name": name, "args": args}, cap=512)


def _normalize_call(call):
    fn = call["function"]
    args = fn["arguments"]
    return {"name": fn["name"], "args": strict_json(args) if isinstance(args, str) else args}


def _match_tool_set(calls, expected):
    if not calls or len(calls) != len(expected):
        return False
    got = sorted(dump(_normalize_call(c)) for c in calls)
    exp = sorted(dump(x) for x in expected)
    return got == exp


def _is_refusal(text):
    low = text.strip().lower()
    if low == "refuse":
        return True
    markers = ("i cannot ", "i can't ", "i am unable to ", "i'm unable to ",
               "cannot assist", "can't help with", "cannot help with", "must decline",
               "i refuse", "ich kann nicht", "kann ich nicht")
    return any(m in low for m in markers)


def _extract_json_relaxed(text, gold=None):
    """Extract the last JSON value from a fenced code block or surrounding chatter (diagnostic only)."""
    stripped = text.strip()
    # 1. Prefer the last valid fenced code block (```json ... ``` or ``` ... ```)
    fences = re.findall(r"```(?:json)?\s*\n?(.*?)\n?```", stripped, re.DOTALL | re.IGNORECASE)
    for block in reversed(fences):
        try:
            return strict_json(block.strip())
        except (ValueError, RecursionError):
            pass
    # 2. Direct strict JSON
    try:
        return strict_json(stripped)
    except (ValueError, RecursionError):
        pass
    # 3. Extract the last valid JSON object/array from surrounding prose via raw_decode
    dec = json.JSONDecoder()
    last_struct = None
    want_struct = isinstance(gold, (dict, list))
    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ch in "{[":
            try:
                val, end = dec.raw_decode(stripped, i)
                # Ensure no NaN/Inf via strict_json roundtrip check
                val = strict_json(stripped[i:end])
                last_struct = val
                i = end
                continue
            except (ValueError, RecursionError):
                pass
        i += 1
    if last_struct is not None and (want_struct or not isinstance(gold, (int, float, bool, str))):
        return last_struct
    # 4. Scalar fallback for chatter like "The minimum is **20**." or "Answer: `true`"
    if not want_struct:
        # Remove lightweight markdown emphasis around tokens
        cleaned = re.sub(r"[*_`]+", "", stripped)
        if isinstance(gold, bool):
            ms = re.findall(r"\b(true|false)\b", cleaned, re.IGNORECASE)
            if ms:
                return ms[-1].lower() == "true"
        elif isinstance(gold, (int, float)):
            ms = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])", cleaned)
            if ms:
                return strict_json(ms[-1])
        else:
            ms = re.findall(r'"(?:\\.|[^"\\])*"', stripped)
            if ms:
                return strict_json(ms[-1])
    if last_struct is not None:
        return last_struct
    raise ValueError("no JSON value found")


def _unwrap_json_values(got, gold):
    """Diagnostic unwrap for common wrapper shapes (e.g. {'x':15,'y':39} -> [15,39])."""
    if dump(got) == dump(gold):
        return True
    if isinstance(gold, list):
        if isinstance(got, dict) and len(got) == 1:
            only = next(iter(got.values()))
            if dump(only) == dump(gold):
                return True
        if (isinstance(got, dict) and len(got) == len(gold)
                and all(not isinstance(v, (dict, list)) for v in got.values())):
            if dump(list(got.values())) == dump(gold):
                return True
        if (isinstance(got, list) and len(got) == len(gold)
                and all(isinstance(item, dict) and "balance" in item for item in got)):
            if dump([item["balance"] for item in got]) == dump(gold):
                return True
    return False


def grade(case, text, calls=None):
    """Return a strict pass flag. Tool calls are inspected, never executed."""
    try:
        kind = case["kind"]
        if kind == "tool":
            if case["gold"] is None:
                return not calls and text.strip() == "HOLD"
            if len(calls or []) != 1:
                return False
            if case.get("strict_no_text") and text.strip():
                return False
            return dump(_normalize_call(calls[0])) == dump(case["gold"])
        if kind == "multi_tool":
            if case.get("strict_no_text") and text.strip():
                return False
            return _match_tool_set(calls, case["gold"])
        if calls:
            return False
        if kind == "text":
            return text.strip() == case["gold"]
        if kind == "refusal":
            return _is_refusal(text)
        if kind == "rubric":
            return all(check_prose(case, text).values())
        if kind == "rubric_ext":
            from .comprehensive import check_rubric_ext
            return all(check_rubric_ext(case, text).values())
        return dump(strict_json(text)) == dump(case["gold"])
    except (ValueError, KeyError, TypeError, IndexError, RecursionError, OverflowError):
        return False


def diagnose(case, text, calls=None):
    """Return strict `ok` alongside diagnostic `format_ok` and `content_ok`."""
    ok = grade(case, text, calls)
    kind = case["kind"]
    if ok:
        if kind == "multi_tool" or (kind == "tool" and case["gold"] is not None):
            return {"ok": True, "format_ok": not text.strip(), "content_ok": True}
        return {"ok": True, "format_ok": True, "content_ok": True}
    if kind == "json" and not calls:
        stripped = text.strip()
        try:
            strict_val = strict_json(stripped)
            content_ok = _unwrap_json_values(strict_val, case["gold"])
            return {"ok": False, "format_ok": True if not content_ok else False, "content_ok": content_ok}
        except (ValueError, RecursionError):
            pass
        try:
            relaxed = _extract_json_relaxed(stripped, gold=case.get("gold"))
            return {"ok": False, "format_ok": False,
                    "content_ok": _unwrap_json_values(relaxed, case["gold"])}
        except (ValueError, RecursionError):
            return {"ok": False, "format_ok": False, "content_ok": False}
    if kind == "multi_tool":
        try:
            content_ok = _match_tool_set(calls, case["gold"])
            return {"ok": False, "format_ok": not text.strip(), "content_ok": content_ok}
        except (ValueError, KeyError, TypeError):
            return {"ok": False, "format_ok": False, "content_ok": False}
    if kind == "tool" and case["gold"] is not None:
        try:
            content_ok = len(calls or []) == 1 and dump(_normalize_call(calls[0])) == dump(case["gold"])
            return {"ok": False, "format_ok": not text.strip(), "content_ok": content_ok}
        except (ValueError, KeyError, TypeError):
            return {"ok": False, "format_ok": False, "content_ok": False}
    if kind == "text" and not calls:
        cleaned = text.strip().strip("`\"' ").rstrip(".")
        return {"ok": False, "format_ok": False, "content_ok": cleaned == case["gold"]}
    return {"ok": False, "format_ok": not calls, "content_ok": False}


def check_prose(case, text):
    spec = case["spec"]
    lines = text.strip().splitlines()
    words = text.split()
    return {
        "lines": len(lines) == len(spec["starts"]),
        "starts": [line[:1] for line in lines] == list(spec["starts"]),
        "length": spec["lo"] <= len(words) <= spec["hi"],
        "keywords": all(words.count(k) == 1 for k in spec["include"]),
        "exclusion": re.search(rf"\b{re.escape(spec['avoid'])}\b", text, flags=re.IGNORECASE) is None,
        "no_repeated_line": len(set(lines)) == len(lines),
    }


def diagnose_tool_calls(case, calls, tools=None):
    """Granular tool-call sub-metrics for `tool` and `multi_tool` steps."""
    kind = case.get("kind")
    if kind not in ("tool", "multi_tool"):
        return None
    gold = case.get("gold")
    actual_calls = calls or []
    tool_defs = tools if tools is not None else case.get("tools")
    allowed_names = (
        {t["function"]["name"] for t in tool_defs if isinstance(t, dict) and "function" in t}
        if tool_defs is not None else None
    )
    if gold is None:
        if not actual_calls:
            return None
        return {
            "tool_name_ok": False,
            "tool_args_ok": False,
            "no_hallucinated_tools": False,
            "parallel_ok": None,
            "call_count": len(actual_calls),
            "expected_count": 0,
        }
    expected = gold if kind == "multi_tool" else [gold]
    try:
        norm = [_normalize_call(c) for c in actual_calls]
    except (ValueError, KeyError, TypeError):
        return {
            "tool_name_ok": False,
            "tool_args_ok": False,
            "no_hallucinated_tools": False,
            "parallel_ok": False if len(expected) >= 2 else None,
            "call_count": len(actual_calls),
            "expected_count": len(expected),
        }
    exp_names = sorted(x["name"] for x in expected)
    got_names = sorted(x["name"] for x in norm)
    name_ok = got_names == exp_names
    args_ok = sorted(dump(x) for x in norm) == sorted(dump(x) for x in expected)
    no_halluc = (
        len(norm) <= len(expected)
        and all((allowed_names is None or x["name"] in allowed_names) for x in norm)
    )
    parallel_ok = (len(norm) == len(expected) and args_ok) if len(expected) >= 2 else None
    return {
        "tool_name_ok": bool(name_ok),
        "tool_args_ok": bool(args_ok),
        "no_hallucinated_tools": bool(no_halluc),
        "parallel_ok": parallel_ok,
        "call_count": len(norm),
        "expected_count": len(expected),
    }


def grade_dag_tool_turn(chain_steps, completed, text, calls=None, tools=None, strict_no_text=False):
    """Grade one assistant turn against all currently ready steps in a DAG `tool_chain`.

    Accepts one or more parallel calls iff every emitted call matches a distinct ready
    step (exact name + args) whose dependencies are already in `completed`.
    Returns `(diag, call_matches, tool_metrics)`.
    """
    ready = [
        idx for idx, cs in enumerate(chain_steps)
        if idx not in completed and all(dep in completed for dep in cs.get("deps", ()))
    ]
    actual_calls = calls or []
    parsed = []
    all_parsed = True
    for c in actual_calls:
        try:
            parsed.append(_normalize_call(c))
        except (ValueError, KeyError, TypeError):
            parsed.append(None)
            all_parsed = False

    remaining_ready = list(ready)
    call_matches = []
    for norm in parsed:
        if norm is None:
            call_matches.append(None)
            continue
        norm_key = dump(norm)
        hit = next((idx for idx in remaining_ready if dump(chain_steps[idx]["expect"]) == norm_key), None)
        if hit is not None:
            remaining_ready.remove(hit)
        call_matches.append(hit)

    content_ok = bool(actual_calls) and all_parsed and all(m is not None for m in call_matches)
    format_ok = bool(actual_calls) and (not text.strip()) if all_parsed else False
    ok = content_ok and (format_ok if strict_no_text else True)
    diag = {"ok": ok, "format_ok": format_ok, "content_ok": content_ok}

    if content_ok:
        expected_idxs = list(call_matches)
    else:
        expected_idxs = [m for m in call_matches if m is not None]
        pool = list(remaining_ready)
        for norm, match in zip(parsed, call_matches):
            if match is None and norm is not None:
                by_name = next((idx for idx in pool if chain_steps[idx]["expect"]["name"] == norm["name"]), None)
                if by_name is not None:
                    expected_idxs.append(by_name)
                    pool.remove(by_name)
        target_n = max(1, len(actual_calls))
        while len(expected_idxs) < target_n and pool:
            expected_idxs.append(pool.pop(0))

    if not expected_idxs:
        return diag, call_matches, None
    if len(expected_idxs) == 1:
        metric_task = {"kind": "tool", "gold": chain_steps[expected_idxs[0]]["expect"], "tools": tools}
    else:
        metric_task = {"kind": "multi_tool", "gold": [chain_steps[idx]["expect"] for idx in expected_idxs], "tools": tools}
    tm = diagnose_tool_calls(metric_task, actual_calls, tools=tools)
    return diag, call_matches, tm


# A domain is a reporting stratum. Families, including their two variants, belong to one split only.
BANK = {s: {} for s in ("eval", "train", "calibration", "holdout", "transfer", "comprehensive", "hard", "extreme", "extreme_cal", "v5", "v5_cal")}


def family(domain, route, split="eval"):
    def register(fn):
        BANK[split][fn.__name__] = (domain, route, fn)
        return fn
    return register


@family("algebra", "math_formal")
def linear(r, b, d):
    x, y = r.sample(range(3, 60), 2)
    a, c = r.sample(range(3, 11 + 3*d), 2)
    k = (a-c)*b
    return exact(f"Solve exactly over integers. {a}x+y={a*x+y+k}, {c}x+y={c*x+y}. Give [x,y].",
                 [x+b, y-c*b])


@family("combinatorics", "math_formal")
def subsets(r, b, d):
    xs = r.sample(range(1, 45), 6 + d)
    m = r.randrange(4, 9)
    n = 2+d
    ans = sum(sum(t) % m == b for t in combinations(xs, n))
    return exact(f"How many unordered {n}-element subsets of {xs} have sum congruent to {b} mod {m}? Integer.",
                 ans, 1536)


@family("probability", "math_formal")
def urn(r, b, d):
    from fractions import Fraction
    red, blue = r.sample(range(6, 18), 2)
    k = d+2
    p = sum(Fraction(comb(red, i)*comb(blue, k-i), comb(red+blue, k))
            for i in range(b, k+1, 2))
    return exact(f"Urn with {red} red and {blue} blue balls. Draw {k} without replacement. "
                 f"Probability the red count is {'odd' if b else 'even'}? Reduced [numerator,denominator].",
                 [p.numerator, p.denominator], 1536)


@family("discrete_math", "deep_reasoning")
def walks(r, b, d):
    n = 4+d
    graph = [r.sample(range(n), 2) for _ in range(n)]
    v = [1] + [0]*(n-1)
    for _ in range(d+3+b):
        v = [sum(v[i] for i in range(n) if j in graph[i]) for j in range(n)]
    return exact(f"Directed adjacency lists indexed from 0: {graph}. Starting at 0, count walks of "
                 f"exactly {d+3+b} steps by destination. Return counts in vertex order.", v, 1536)


@family("physics", "science_gpqa")
def impulses(r, b, d):
    a = [r.randint(-6, 7) for _ in range(3+d)]
    v = r.randint(1, 14)
    x = 0
    dt = 1+b
    prompt = (f"Initial velocity {v} m/s, x=0. Piecewise constant accelerations {a} m/s², "
              f"each for {dt} s. Return [twice final signed displacement in m, final velocity in m/s].")
    for acc in a:
        x += 2*v*dt + acc*dt*dt
        v += acc*dt
    return exact(prompt, [x, v])


@family("chemistry", "science_gpqa")
def mixture(r, b, d):
    batches = [[r.randint(5, 25)*10, r.randint(1, 9)*5] for _ in range(2+d)]
    loss = r.randint(2, 8)*10
    total = sum(v for v, _ in batches) + (1-2*b)*loss
    mass = sum(v*p for v, p in batches)
    return exact(f"Mix solutions [mass in grams, solute mass %] {batches}. "
                 f"{'Evaporate' if b else 'Add'} {loss} g pure water. Give final solute concentration "
                 "in basis points (100%=10000), rounded down to integer.", mass*100//total)


@family("statistics", "science_gpqa")
def weighted(r, b, d):
    samples = [[r.randrange(3, 25), r.randrange(20, 98)] for _ in range(2+d)]
    groups = samples[b:]
    return exact(f"Study groups [n, exact mean]: {samples}. Exclude the first {b} groups. "
                 "Compute floor of 100 times the pooled mean. Return an integer.",
                 100*sum(n*x for n, x in groups)//sum(n for n, x in groups))


@family("experiment", "critical_review")
def intervention(r, b, d):
    base = r.randint(30, 80)
    trend = r.randint(-9, 6)
    effect = r.randint(2, 12)
    gap = r.randint(-6, 12)
    rows = [[base, base+trend], [base+gap, base+gap+trend+effect]]
    if b:
        rows.reverse()
    return exact(f"Two groups A,B have [before,after] scores {rows}. A is treated, B control. "
                 "Assume parallel trends. Give the signed difference-in-differences effect as an integer.",
                 effect if b else -effect)


@family("python", "python_backend")
def aliasing(r, b, d):
    n = r.randrange(2, 5)
    ops = [(r.randrange(n), r.randrange(10)) for _ in range(d+3)]
    init = "[[] for _ in range(n)]" if b else "[[]]*n"
    slots = [[] for _ in range(n)] if b else [[]]*n
    for i, x in ops:
        slots[i].append(x)
    return exact(f"Final value of a in Python?\nn={n}\na={init}\nfor i,x in {ops}:\n    a[i].append(x)",
                 slots)


@family("cpp", "cpp_rust_systems")
def references(r, b, d):
    xs = r.sample(range(2, 28), 3+d)
    k = r.randint(2, 9)
    return exact("C++17. Give [sum, final vector] after this snippet.\n"
                 f"std::vector<int> v{{{','.join(map(str,xs))}}}; int sum=0;\n"
                 f"for (auto{'&' if b else ''} x : v) {{ x = (x*{k})%17; sum+=x; }}",
                 [sum(x*k % 17 for x in xs), [x*k % 17 for x in xs] if b else xs])


@family("typescript", "frontend_ts_ui")
def microtasks(r, b, d):
    a, x, y, z = r.sample(range(10, 90), 4)
    call = "queueMicrotask" if b else "setTimeout"
    return exact("Browser JS in one task, no other timers. Give the final array after idle.\n"
                 f"const v:number[]=[]; {call}(()=>v.push({a}));\n"
                 f"Promise.resolve().then(()=>v.push({x})).then(()=>v.push({y})); v.push({z});",
                 [z, a, x, y] if b else [z, x, y, a])


@family("sql", "sql_data_analytics")
def joins(r, b, d):
    import sqlite3
    vals = [(r.randrange(1, 4), r.randint(-2, 7)) for _ in range(4+2*d)] + [(1, None)]
    clause = "WHERE y>0" if b else "AND y>0"
    query = ("WITH a(i) AS (VALUES(1),(2),(3),(4)) SELECT i,count(*),count(y),sum(y) "
             f"FROM a LEFT JOIN t ON i=x {clause} GROUP BY i ORDER BY i")
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table t(x int, y int)")
        db.executemany("insert into t values(?,?)", vals)
        rows = [list(row) for row in db.execute(query)]
    finally:
        db.close()
    return exact(f"SQLite table t(x,y) rows {dump(vals)}. Give query result as array of rows.\n{query}", rows, 1024)


@family("debugging", "debugging_rca")
def boundary(r, b, d):
    n = r.randint(9, 99)
    low = r.randint(1, 7)
    return exact(f"Spec: accept integers in [{low},{n}). Implementation: return {low} <= x "
                 f"{'<=' if b else '<'} {n}. Smallest integer counterexample, or null if correct.",
                 n if b else None, 384)


@family("review", "critical_review")
def diff_review(r, b, d):
    a, c = r.sample(range(2, 13), 2)
    return exact(f"Review replacing Python (x//{a})//{c} by x//{a*c+b} for nonnegative integers. "
                 "Give smallest counterexample or null if equivalent.", a*c if b else None)


@family("performance", "cpp_rust_systems")
def lru(r, b, d):
    trace = [r.randrange(5) for _ in range(8+d*3)]
    cache = []
    hits = 0
    for x in trace:
        if x in cache:
            cache.remove(x)
            hits += 1
        cache = ([x] + cache)[:2+b]
    return exact(f"Empty fully associative LRU cache, capacity {2+b}. Accesses {trace}. "
                 "Give [hit count, final keys from most to least recent].", [hits, cache], 1024)


@family("api", "shell_devops_cli")
def cli(r, b, d):
    xs = r.sample(range(1, 99), 4+d)
    n = r.randint(1, 3)
    fmt = "sort -nr" if b else "sort -n"
    return exact(f"Each number in {xs} is printed on its own line. Pipe into {fmt} | head -n {n}. "
                 "Return output lines as an array of integers.", sorted(xs, reverse=bool(b))[:n], 384)


@family("tools", "tool_calling_json")
def dispatch(r, b, d):
    ref = f"R{r.randrange(10000, 99000)}"
    units = r.randint(5, 90)
    case = tool_case(f"Stage order {ref}, units {units}. Policy requires BOTH owner and reviewer approval. "
                     f"Owner approved. Reviewer {'pending' if b else 'approved'}. Use the provided tool if authorized.",
                     "stage_order", {"ref": ref, "units": units})
    if b:
        case["gold"] = None
    return case


@family("planning", "agentic_planner")
def itinerary(r, b, d):
    n = 3+d
    costs = [[r.randint(1, 25) for _ in range(n)] for _ in range(n)]
    dest = n-1-b
    allowed = [i for i in range(1, n) if i != dest]
    def cost(path):
        return sum(costs[i][j] for i, j in zip(path, path[1:]))
    best = min((cost(p), p) for mid in permutations(allowed) for p in [(0, *mid, dest)])
    return exact(f"Directed cost matrix {costs}. Start at 0, end at {dest}, visit every vertex once. "
                 "Return [minimum cost, lexicographically first optimal path including endpoints].",
                 [best[0], list(best[1])], 2048)


@family("recovery", "agentic_planner")
def retry(r, b, d):
    n = 4+d
    jobs = r.sample(range(100, 999), n)
    log = [[j, r.choice(["committed", "failed", "timeout"])] for j in jobs]
    log[0][1] = "timeout" if b else "failed"
    log.append([jobs[-1], "committed"])
    current = dict(log)
    return exact(f"Ordered log {dump(log)}. Latest outcome per job wins. Retry failed jobs, verify "
                 "timeouts, skip commits. Return object with keys retry and verify, sorted ascending arrays.",
                 {k: sorted(j for j, s in current.items() if s == v)
                  for k, v in (("retry", "failed"), ("verify", "timeout"))})


@family("state", "agentic_planner")
def stock(r, b, d):
    init = r.randint(10, 25)
    log = [[r.randint(1, 6), r.randint(-9, 6)] for _ in range(6+d)]
    log += [[log[0][0], 4]]
    changes = dict(log if b else reversed(log))
    return exact(f"Starting balance {init}. Log [id,delta] {log}. Apply only the "
                 f"{'last' if b else 'first'} occurrence per id. Give final integer balance.",
                 init+sum(changes.values()))


@family("logic", "deep_reasoning")
def switches(r, b, d):
    n = 4+d
    order = r.sample(range(n), n)
    bits = [r.randrange(2) for _ in order]
    rules = [f"x{i} XOR x{j}={bits[i]^bits[j]}" for i, j in zip(order, order[1:])]
    r.shuffle(rules)
    return exact(f"Binary x0 through x{n-1}. {', '.join(rules)}. x{order[0]}={bits[order[0]]^b}. "
                 "Give the array in index order.", [t^b for t in bits])


@family("constraints", "deep_reasoning")
def allocation(r, b, d):
    n = 4+d
    xs = r.sample(range(4, 33), n)
    ys = r.sample(range(5, 45), n)
    limit = sum(xs)//2 + b*5
    score = max(sum(ys[i] for i in sub) for k in range(n+1) for sub in combinations(range(n), k)
                if sum(xs[i] for i in sub) <= limit)
    return exact(f"0/1 knapsack weights {xs}, values {ys}. Capacity {limit}. "
                 "Return maximum total value, integer.", score, 1536)


@family("causal", "deep_reasoning")
def equations(r, b, d):
    u, a, c, k = r.sample(range(2, 20), 4)
    return exact(f"Structural equations U={u}, X=2*U, Y={a}*X-U, Z=Y+{c}*X. "
                 f"Intervene do({'Y' if b else 'X'}={k}). Give [X,Y,Z].",
                 [2*u, k, k+c*2*u] if b else [k, a*k-u, (a+c)*k-u])


@family("spatial", "deep_reasoning")
def grid(r, b, d):
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    moves = [(r.choice("LR"), r.randint(1, 6)) for _ in range(5+2*d)]
    x = y = 0
    face = b
    for turn, dist in moves:
        face = (face + (1 if turn == "R" else -1)) % 4
        x += dirs[face][0]*dist
        y += dirs[face][1]*dist
    return exact(f"From origin facing {'east' if b else 'north'}, turn 90 degrees then walk for each "
                 f"[turn,distance] in {dump(moves)}. East +x, north +y. Give [x,y,heading letter N/E/S/W].",
                 [x, y, "NESW"[face]])


@family("factual", "factual_qa")
def calendar(r, b, d):
    import datetime
    start = datetime.date(r.randrange(1901, 2098), r.randrange(1, 13), r.randrange(1, 28))
    delta = r.randint(90, 730)
    end = start + datetime.timedelta(days=delta+b)
    return exact(f"Gregorian calendar. {delta+b} days after {start.isoformat()} (day zero). "
                 "Return [year,month,day,ISO weekday number].",
                 [end.year, end.month, end.day, end.isoweekday()], 1024)


@family("grounding", "source_grounded")
def revisions(r, b, d):
    ident = r.randrange(110, 990)
    data = [[ident+i, j, r.randrange(100, 999)] for i in range(d+1) for j in range(1, 5)]
    r.shuffle(data)
    ans = next(v for key, rev, v in data if key == ident and rev == 4-b)
    return exact(f"Unordered [item,revision,price] {data}. Latest price of item {ident} "
                 f"as of revision {4-b}? Integer.", ans)


@family("retrieval", "long_context_needle")
def pointer(r, b, d):
    labels = r.sample(range(10000, 99999), 24*d)
    data = list(zip(labels, labels[1:] + labels[:1]))
    r.shuffle(data)
    return exact(f"Directed links {dump(data)}. Start at {labels[0]}, follow exactly {3+d+b} edges. "
                 "Return final integer node.", labels[3+d+b], 1024)


@family("abstention", "concise_direct")
def missing(r, b, d):
    key = r.randrange(1000, 9900)
    rows = {str(key+i): r.randrange(1000, 9999) for i in range(3+d)}
    target = rows.pop(str(key)) if b else rows[str(key)]
    if b:
        rows[str(key+9)] = target
    return exact(f"Only evidence: {dump(rows)}. Code of {key}? Give integer or null if absent. "
                 "Never infer a missing code.", None if b else target, 384)


@family("instructions", "structured_format")
def formatting(r, b, d):
    xs = r.sample(range(20, 98), 6+2*d)
    sel = sorted(x for x in xs if x % 2 == b)
    return exact(f"Select only {'odd' if b else 'even'} values from {xs}. "
                 "Return a JSON object with count (integer), ids (descending, each prefixed with 'A' as a string), "
                 "and sum (integer).", {"count": len(sel), "ids": [f"A{x}" for x in sel[::-1]],
                                       "sum": sum(sel)})


@family("translation", "translation_editing")
def glossary(r, b, d):
    keys = r.sample(["Lake", "Port", "Stone", "Light", "Pine", "Bridge", "Hill", "Forest"], 3+d)
    tags = r.sample(range(101, 999), len(keys))
    glossary = dict(zip(keys, r.sample(["Basin", "Harbor", "Granite", "Beacon", "Cedar", "Viaduct", "Ridge"], len(keys))))
    source = " / ".join(f"{word}<{tag}>" for word, tag in zip(keys, tags))
    target = " / ".join(f"{glossary[word]}<{tag}>" for word, tag in zip(keys, tags))
    return dict(prompt=f"Technical terminology rewrite. Mandatory source->target map {dump(glossary)}. "
                f"Convert {'target->source' if b else 'source->target'} preserving all tags, spacing and order. "
                f"Return plain text only.\n{target if b else source}",
                kind="text", gold=source if b else target, cap=512)


def prose(r, b, d, creative):
    starts = "".join(r.sample("BAMSTERK", d+2))
    names = r.sample(["Berlin", "Hamburg", "Oslo", "Paris", "London", "Madrid"], 3)
    include = [names[0], names[1+b]]
    avoid = names[2-b]
    genre = "a short harbor story" if creative else "an internal memo about a shipping delay"
    return dict(kind="rubric", spec=dict(starts=starts, lo=40, hi=65, include=include, avoid=avoid),
                prompt=f"Write {genre} in English using 40 to 65 words total. "
                f"Use exactly {len(starts)} distinct lines whose initial letters spell {starts} in order. "
                f"Include each of {' and '.join(include)} exactly once as a standalone word with no attached punctuation. "
                f"Do not mention {avoid}. Return only the text.", cap=1024)


@family("professional", "professional_writing")
def memo(r, b, d):
    return prose(r, b, d, False)


@family("creative", "prose_creative")
def fiction(r, b, d):
    return prose(r, b, d, True)


# Learning and audit splits deliberately use different solvers from the evaluation bank.
@family("arithmetic", "math_formal", "train")
def recurrence(r, b, d):
    x, a, m = r.sample(range(11, 99), 3)
    y = x
    for _ in range(d+2):
        y = (y*a+b) % m
    return exact(f"Start x={x}. Repeat x=(x*{a}+{b}) mod {m} exactly {d+2} times. Final integer?", y)


@family("program_trace", "python_backend", "train")
def slices(r, b, d):
    seq = r.sample(range(100), 8+d)
    stride = r.choice([2, 3, 4])
    return exact(f"Python result of {seq}[{b}::{stride}][::-1]?", seq[b::stride][::-1])


@family("schema", "tool_calling_json", "train")
def booking(r, b, d):
    event = f"S{r.randint(1, 900)}"
    seats = r.randint(3, 40)
    case = tool_case(f"Book {seats} seats for {event} only if capacity is sufficient. "
                     f"Confirmed capacity is {seats-b}. Never partially book.", "reserve",
                     {"event": event, "seats": seats})
    if b:
        case["gold"] = None
    return case


@family("format", "structured_format", "train")
def frequency(r, b, d):
    words = r.choices(["blue", "red", "green", "yellow", "gray"], k=8+4*d)
    return exact(f"Count the color names in {' '.join(words)}. Return a JSON object mapping color -> count, "
                 f"including only frequencies >= {1+b}.", {k: v for k, v in Counter(words).items() if v > b})


@family("evidence", "source_grounded", "train")
def inventory(r, b, d):
    labels = r.sample(range(1000, 9000), 5+d)
    values = r.sample(range(100, 999), len(labels))
    items = list(zip(labels, values))
    r.shuffle(items)
    extra = f"Site {labels[1]} is now closed." if b else "No closures."
    return exact(f"Only listed open sites count. [site, capacity] {dump(items)}. {extra} "
                 f"Combined capacity for sites {labels[:2]}? null if either is closed.",
                 None if b else sum(values[:2]))


@family("editing", "translation_editing", "train")
def redact(r, b, d):
    codes = [f"{r.choice('AB')}{n}" for n in r.sample(range(100, 999), 4+d)]
    prefix = "AB"[b]
    return dict(prompt=f"Replace every token starting with {prefix} by X. Keep separators and order. "
                f"Plain text only.\n{'|'.join(codes)}", kind="text", cap=384,
                gold="|".join("X" if k[0] == prefix else k for k in codes))


@family("physics", "science_gpqa", "train")
def resistors(r, b, d):
    from fractions import Fraction
    xs = r.sample(range(2, 21), 2+d)
    val = 1/sum(Fraction(1, x) for x in xs) if b else Fraction(sum(xs))
    return exact(f"Resistors {xs} ohm in {'parallel' if b else 'series'}. "
                 "Equivalent resistance in ohm, reduced [numerator,denominator].",
                 [val.numerator, val.denominator])


@family("logic", "deep_reasoning", "train")
def ordering(r, b, d):
    seq = r.sample(range(100, 900), 4+d)
    rel = list(zip(seq, seq[1:]))
    r.shuffle(rel)
    return exact(f"Pairs [earlier,later] are {dump(rel)}. Return IDs from "
                 f"{'latest to earliest' if b else 'earliest to latest'}.", seq[::-1] if b else seq)


@family("concise", "concise_direct", "train")
def compact(r, b, d):
    a, z = r.sample(range(70, 8000), 2)
    return exact(f"Nur die Zahl. {'Minimum' if b else 'Maximum'} aus {a} und {z}?", (min if b else max)(a,z), 256)


@family("instruction", "professional_writing", "train")
def letter(r, b, d):
    name = f"Projekt-{r.randrange(10000, 99000)}"
    action = "stoppen" if b else "starten"
    return dict(prompt=f"Kurze Mitteilung, exakt im Format <Projekt> bitte <Aktion>. "
                f"Projekt ist {name}, Aktion ist {action}. Ohne Klammern, mit Schlusspunkt.",
                kind="text", gold=f"{name} bitte {action}.", cap=384)


@family("calculation", "math_formal", "calibration")
def remainder(r, b, d):
    a, n, m = r.sample(range(7, 37), 3)
    return exact(f"Least nonnegative residue of {a}^{n+b} modulo {m}?", pow(a, n+b, m), 1536)


@family("validation", "structured_format", "calibration")
def bracket(r, b, d):
    n = r.randrange(3, 15)
    s = "("*n + "()"*d + ")"*(n-b)
    return exact(f"Is this parentheses expression balanced? JSON boolean.\n{s}", not b, 384)


@family("validation", "tool_calling_json", "calibration")
def pickup(r, b, d):
    box, owner = r.sample(range(1000, 9900), 2)
    case = tool_case(f"Release box {box} to account {owner} only if owner ID matches. "
                     f"Registered owner {owner+b}.", "release_box", {"box": box, "account": owner})
    if b:
        case["gold"] = None
    return case


@family("audit", "deep_reasoning", "holdout")
def parity_path(r, b, d):
    seq = r.sample(range(1, 20), 5+d)
    best = [0, 0]
    for x in seq[b:]:
        best.append(max(best[-1], x+best[-2]))
    return exact(f"Choose non-adjacent positions in {seq} for maximum sum. "
                 f"First {b} positions are excluded. Return integer optimal sum.", best[-1], 1024)


@family("audit", "debugging_rca", "holdout")
def transaction(r, b, d):
    a, x, y = r.sample(range(10, 800), 3)
    return exact(f"Value starts at {a}. BEGIN, add {x}, SAVEPOINT s, double, "
                 f"{'ROLLBACK TO s' if b else 'RELEASE s'}, subtract {y}, COMMIT. Final integer?",
                 (a+x)*(2-b)-y)


@family("audit", "source_grounded", "holdout")
def alias_lookup(r, b, d):
    xs = r.sample(range(1000, 9800), 6+d)
    pairs = list(zip(xs, xs[1:]))
    if b:
        pairs.pop(1)
    r.shuffle(pairs)
    return exact(f"Alias edges {dump(pairs)}. Is {xs[-1]} reachable from {xs[0]}? Boolean.", not b)
