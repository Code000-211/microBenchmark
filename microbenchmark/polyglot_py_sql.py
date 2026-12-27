"""Hardened Python (CDCL SAT + UNSAT Core & Stratified Aggregate Datalog) and SQL (Stateful FEFO Expiring-Lot Inventory & PERT Critical-Path FS+SS) tasks.

Completes the 6-language x 4-task = 24 Polyglot Coding core roster in `extreme`
and its 100% disjoint mirror in `extreme_cal`.
"""
import json
import random
import sqlite3

from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case["category"] = category
            case["tier"] = "core"
            case["language"] = language
            case["cap"] = DEFAULT_CAP
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# Python Family: CDCL SAT + Assumptions + UNSAT Core & Stratified Aggregate Datalog
# =====================================================================

def _make_pigeonhole_cnf(pigeons: int, holes: int):
    clauses = []
    for p in range(pigeons):
        clauses.append([p * holes + h + 1 for h in range(holes)])
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses.append([-(p1 * holes + h + 1), -(p2 * holes + h + 1)])
    return pigeons * holes, clauses


def _make_tseitin_cnf(n_nodes: int, edges, parities, seed: int):
    clauses = []
    adj = [[] for _ in range(n_nodes)]
    for ei, (u, v) in enumerate(edges, start=1):
        adj[u].append(ei)
        adj[v].append(ei)
    for u in range(n_nodes):
        vs = adj[u]
        k = len(vs)
        target = parities[u] & 1
        for mask in range(1 << k):
            ones = bin(mask).count("1")
            if (ones & 1) != target:
                clauses.append([(-vs[i] if ((mask >> i) & 1) else vs[i]) for i in range(k)])
    rng = random.Random(seed)
    rng.shuffle(clauses)
    return len(edges), clauses


def _make_planted_3sat(n_vars: int, n_clauses: int, seed: int):
    rng = random.Random(seed)
    sol = [rng.choice((True, False)) for _ in range(n_vars + 1)]
    clauses = []
    for _ in range(n_clauses):
        vs = rng.sample(range(1, n_vars + 1), 3)
        lits = [v if rng.random() < 0.5 else -v for v in vs]
        if not any((lit > 0 and sol[lit]) or (lit < 0 and not sol[-lit]) for lit in lits):
            idx = rng.randrange(3)
            lits[idx] = -lits[idx]
        clauses.append(lits)
    return n_vars, clauses


def _py_cdcl_case(cal=False):
    fn = "solve_cdcl_assumptions" if cal else "solve_assumptions"
    if not cal:
        # 1. SAT with assumptions
        t1_n, t1_c, t1_a = 6, [[1, 2], [-1, 3], [-2, -3], [3, 4], [-4, 5], [-5, 6]], [1, 6]
        # 2. UNSAT core extraction: 3 core assumptions out of 12 (9 irrelevant decoys!)
        t2_n = 16
        t2_c = [
            [-1, 13], [-2, 14], [-13, -14, -3],
            [4, 15], [5, -15], [6, 16], [-7, 16], [8, 9], [-10, 11], [12, -16],
        ]
        t2_a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        # 3. Contradictory pair of assumptions among 10 assumptions (core <= 2!)
        t3_n = 12
        t3_c = [[-1, 11], [-11, 12], [-12, -2], [3, 4], [5, 6], [7, 8], [9, 10]]
        t3_a = [3, 4, 1, 5, 6, 2, 7, 8, 9, 10]
        # 4. PHP(6, 5) with 4 decoy assumptions (core must be empty [])
        t4_n0, t4_c = _make_pigeonhole_cnf(6, 5)
        t4_n = t4_n0 + 4
        t4_a = [t4_n0 + 1, t4_n0 + 2, t4_n0 + 3, t4_n0 + 4]
        # 5. Tseitin UNSAT gated by selector variable s=28 (only s in core out of 8 assumptions!)
        edges18 = [(i, (i + 1) % 18) for i in range(18)] + [(i, (i + 9) % 18) for i in range(9)]
        par_unsat = [1 if i in (0, 4, 11) else 0 for i in range(18)]
        t5_n0, t5_raw = _make_tseitin_cnf(18, edges18, par_unsat, 710)
        sel = t5_n0 + 1
        t5_c = [cl + [-sel] for cl in t5_raw]
        t5_n = t5_n0 + 8
        t5_a = [sel] + [t5_n0 + k for k in range(2, 9)]
        # 6. Planted 3-SAT near threshold (100 vars, 420 clauses) -> SAT!
        t6_n, t6_c = _make_planted_3sat(100, 420, 720)
        t6_a = []
        # 7. Conflicting direct assumption pair [5, -5] among decoys -> core <= 2
        t7_n, t7_c, t7_a = 8, [[1, 2], [3, 4]], [1, 3, 5, 6, -5, 7]
        # 8. Irreducible MUS trap: {1, 2, 3} is UNSAT, while {1, 2} and {2, 4} are the two size-2 MUSes
        # (via auxiliary vars 11..14); naive single-pass analyze_final can include redundant assumptions.
        t8_n = 14
        t8_c = [
            [-1, 11], [-2, 12], [-11, -12, 13], [-13, -1], [-13, -3],
            [-1, -2, -3], [-4, 14], [-14, -2], [5, 6], [7, 8],
        ]
        t8_a = [3, 4, 1, 2, 5, 6, 7, 8]
    else:
        # 100% disjoint extreme-cal instances (distinct variables, clauses, graphs, seeds!)
        t1_n, t1_c, t1_a = 7, [[1, -2], [2, 3], [-3, 4], [4, 5], [-5, 6], [6, -7]], [-1, 7]
        t2_n = 17
        t2_c = [
            [-2, 14], [-5, 15], [-9, 16], [-14, -15, -16],
            [1, 17], [-3, 17], [4, 6], [-7, 8], [10, 11], [-12, 13],
        ]
        t2_a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        t3_n = 13
        t3_c = [[-4, 12], [-12, 13], [-13, -8], [1, 2], [3, 5], [6, 7], [9, 10], [10, 11]]
        t3_a = [1, 2, 4, 5, 6, 8, 9, 10, 11]
        t4_n0, t4_c = _make_pigeonhole_cnf(5, 4)
        t4_n = t4_n0 + 5
        t4_a = [t4_n0 + 1, t4_n0 + 2, t4_n0 + 3, t4_n0 + 4, t4_n0 + 5]
        edges16 = [(i, (i + 1) % 16) for i in range(16)] + [(i, (i + 8) % 16) for i in range(8)]
        par_unsat = [1 if i in (1, 5, 12) else 0 for i in range(16)]
        t5_n0, t5_raw = _make_tseitin_cnf(16, edges16, par_unsat, 910)
        sel = t5_n0 + 1
        t5_c = [cl + [-sel] for cl in t5_raw]
        t5_n = t5_n0 + 7
        t5_a = [sel] + [t5_n0 + k for k in range(2, 8)]
        t6_n, t6_c = _make_planted_3sat(96, 400, 920)
        t6_a = []
        t7_n, t7_c, t7_a = 9, [[2, 3], [4, -6]], [2, 4, -7, 8, 7, 9]
        t8_n = 15
        t8_c = [
            [-2, 12], [-3, 13], [-12, -13, 14], [-14, -2], [-14, -4],
            [-2, -3, -4], [-5, 15], [-15, -3], [6, 7], [8, 9],
        ]
        t8_a = [4, 5, 2, 3, 6, 7, 8, 9]

    cases_data = [
        ("sat_with_assumptions", t1_n, t1_c, t1_a, True, 0),
        ("core_3_of_12", t2_n, t2_c, t2_a, False, 3),
        ("core_chain_2_of_10", t3_n, t3_c, t3_a, False, 2),
        ("php_6_5_empty_core", t4_n, t4_c, t4_a, False, 0),
        ("gated_tseitin18_core1", t5_n, t5_c, t5_a, False, 1),
        ("planted_100v_420c_sat", t6_n, t6_c, t6_a, True, 0),
        ("opposite_assumptions_core2", t7_n, t7_c, t7_a, False, 2),
        ("irreducible_mus_trap", t8_n, t8_c, t8_a, False, 2),
    ]
    harness = f'''
import json
import solution

CASES = json.loads({json.dumps(json.dumps(cases_data))})
fn = getattr(solution, {fn!r}, None)
if not callable(fn):
    print(json.dumps({{"ok": False, "passed": 0, "total": len(CASES), "error": "missing function {fn}"}}))
    raise SystemExit(0)

# Independent tiny verifier to check whether clauses + core is genuinely UNSAT on small core cases
def is_sat_small(n_vars, clauses):
    # Used only to verify UNSAT core validity on small instances (n <= 20)
    cl_list = [list(set(c)) for c in clauses]
    def dpll(cls, assign):
        changed = True
        while changed:
            changed = False
            new_cls = []
            for c in cls:
                sat = False
                rem = []
                for l in c:
                    v = abs(l)
                    if v in assign:
                        if (l > 0) == assign[v]:
                            sat = True; break
                    else:
                        rem.append(l)
                if sat:
                    continue
                if not rem:
                    return False
                if len(rem) == 1:
                    l = rem[0]
                    assign[abs(l)] = (l > 0)
                    changed = True
                else:
                    new_cls.append(rem)
            cls = new_cls
        if not cls:
            return True
        lit = min(cls, key=len)[0]
        v = abs(lit)
        for val in (True, False):
            a2 = dict(assign); a2[v] = val
            if dpll(cls, a2):
                return True
        return False
    return dpll(cl_list, {{}})

passed = 0
errors = []
for name, n_vars, clauses, assumptions, exp_sat, max_core in CASES:
    try:
        res = fn(n_vars, [list(c) for c in clauses], list(assumptions))
        if not isinstance(res, dict) or "sat" not in res:
            errors.append(f"{{name}}: expected dict with 'sat' key")
            continue
        if exp_sat:
            if not res.get("sat"):
                errors.append(f"{{name}}: expected SAT, got UNSAT")
                continue
            ans = res.get("model")
            if not isinstance(ans, list) or len(ans) != n_vars:
                errors.append(f"{{name}}: invalid model len")
                continue
            vals = {{}}
            bad = False
            for lit in ans:
                if type(lit) is not int or lit == 0 or abs(lit) > n_vars or abs(lit) in vals:
                    bad = True; break
                vals[abs(lit)] = lit > 0
            if bad or len(vals) != n_vars:
                errors.append(f"{{name}}: invalid model literals")
                continue
            ok_cl = all(any((l > 0 and vals[l]) or (l < 0 and not vals[-l]) for l in cl) for cl in clauses)
            ok_as = all((a > 0 and vals[a]) or (a < 0 and not vals[-a]) for a in assumptions)
            if ok_cl and ok_as:
                passed += 1
            else:
                errors.append(f"{{name}}: model violates clause or assumption")
        else:
            if res.get("sat"):
                errors.append(f"{{name}}: expected UNSAT, got SAT")
                continue
            core = res.get("unsat_core")
            if not isinstance(core, list):
                errors.append(f"{{name}}: missing unsat_core list")
                continue
            aset = set(assumptions)
            if any(a not in aset for a in core) or len(core) != len(set(core)):
                errors.append(f"{{name}}: unsat_core not unique subset of assumptions: {{core}}")
                continue
            if len(core) > max_core:
                errors.append(f"{{name}}: unsat_core too large (len={{len(core)}} > {{max_core}}): {{core}}")
                continue
            # Verify core is genuinely UNSAT AND irreducible (true Minimal Unsatisfiable Subset!)
            if n_vars <= 20:
                if is_sat_small(n_vars, clauses + [[a] for a in core]):
                    errors.append(f"{{name}}: claimed unsat_core {{core}} is actually SAT!")
                    continue
                non_min = None
                for idx_c in range(len(core)):
                    sub = core[:idx_c] + core[idx_c + 1:]
                    if not is_sat_small(n_vars, clauses + [[a] for a in sub]):
                        non_min = core[idx_c]
                        break
                if non_min is not None:
                    errors.append(f"{{name}}: unsat_core {{core}} is NOT minimal (dropping {{non_min}} is still UNSAT)")
                    continue
            elif name == "gated_tseitin18_core1":
                # Selector literal `assumptions[0]` MUST be in core!
                if core != [assumptions[0]]:
                    errors.append(f"{{name}}: expected core [{{assumptions[0]}}], got {{core}}")
                    continue
            passed += 1
    except Exception as exc:
        errors.append(f"{{name}}: {{type(exc).__name__}}: {{exc}}")

print(json.dumps({{"ok": passed == len(CASES), "passed": passed, "total": len(CASES), "error": "; ".join(errors[:2])}}))
'''
    prompt = (
        f"Write Python function `{fn}(num_vars: int, clauses: list[list[int]], assumptions: list[int]) -> dict` "
        "implementing an **Incremental CDCL SAT Solver with Irreducible Minimal UNSAT Core (MUS) Extraction** (pure Python stdlib, 3s CPU budget).\n"
        "- Variables are `1..num_vars`; positive int `v` = True, `-v` = False.\n"
        "- Must find a satisfying assignment satisfying ALL `clauses` AND ALL unit `assumptions`:\n"
        "  - If SAT: return `{\"sat\": True, \"model\": [l_1, ..., l_n]}` (every variable `1..num_vars` signed).\n"
        "  - If UNSAT: return `{\"sat\": False, \"unsat_core\": [...]}` where `unsat_core` is a **deduplicated, irreducible (minimal) subset of `assumptions`**: "
        "`clauses + [[a] for a in unsat_core]` MUST be UNSAT, AND removing ANY single literal from `unsat_core` MUST make it SAT! "
        "(In particular, if `clauses` alone are UNSAT without assumptions, `unsat_core` MUST be `[]`; single-pass conflict analysis alone may leave redundant assumptions, so minimize the core!)\n"
        "- Must solve PHP(6,5), selector-gated 18-node Tseitin UNSAT, and 100-variable threshold 3-SAT within 3 seconds.\n"
        "Return ONLY Python code."
    )
    return dict(
        kind="ml_eval", prompt=prompt, gold=fn,
        spec={"solution_file": "solution.py", "hidden_harness": harness, "total_tests": len(cases_data)},
    )


def _ref_eval_datalog(facts, rules, query_pred):
    """Exact Stratified Datalog evaluator with negation AND head aggregates (`min`, `max`, `sum`, `count`)."""
    preds = set(facts.keys())
    deps = []
    agg_ops = {"min", "max", "sum", "count"}

    def is_agg(term):
        return isinstance(term, list) and len(term) == 2 and term[0] in agg_ops

    for head, body in rules:
        hp, hargs = head[0], head[1]
        preds.add(hp)
        has_agg = any(is_agg(a) for a in hargs)
        for lit in body:
            if lit[0] in ("<", "<=", ">", ">=", "!=", "="):
                continue
            neg = lit[0] == "not"
            atom = lit[1] if neg else lit
            bp = atom[0]
            preds.add(bp)
            # BOTH negation AND aggregation require strict stratification (body strictly lower stratum!)
            deps.append((hp, bp, neg or has_agg))

    stratum = {p: 0 for p in preds}
    n_p = max(1, len(preds))
    for _ in range(n_p + 1):
        changed = False
        for hp, bp, strict in deps:
            need = stratum[bp] + (1 if strict else 0)
            if stratum[hp] < need:
                stratum[hp] = need
                changed = True
                if stratum[hp] >= n_p:
                    return None
        if not changed:
            break

    db = {p: {tuple(t) for t in facts.get(p, ())} for p in preds}
    max_s = max(stratum.values(), default=0)

    def is_var(x):
        return isinstance(x, str) and len(x) > 0 and x[0].isupper()

    def eval_expr(ex, env):
        if isinstance(ex, list) and len(ex) == 3 and ex[0] in ("+", "-", "*"):
            a, b = eval_expr(ex[1], env), eval_expr(ex[2], env)
            return a + b if ex[0] == "+" else (a - b if ex[0] == "-" else a * b)
        return env[ex] if is_var(ex) else ex

    for s in range(max_s + 1):
        s_rules = [(h, b) for h, b in rules if stratum[h[0]] == s]
        while True:
            added = False
            for head, body in s_rules:
                hp, hargs = head[0], head[1]
                has_agg = any(is_agg(a) for a in hargs)
                pos = [lit for lit in body if lit[0] not in ("not", "<", "<=", ">", ">=", "!=", "=")]
                negs = [lit[1] for lit in body if lit[0] == "not"]
                cmps = [lit for lit in body if lit[0] in ("<", "<=", ">", ">=", "!=", "=")]
                matches = []

                def match_pos(idx, env):
                    if idx == len(pos):
                        for natom in negs:
                            tup = tuple(env[a] if is_var(a) else a for a in natom[1])
                            if tup in db.get(natom[0], ()):
                                return
                        for op, lhs, rhs in cmps:
                            if op == "=" and is_var(lhs) and lhs not in env:
                                env = dict(env)
                                env[lhs] = eval_expr(rhs, env)
                                continue
                            lv, rv = eval_expr(lhs, env), eval_expr(rhs, env)
                            ok_c = (lv < rv if op == "<" else lv <= rv if op == "<=" else lv > rv if op == ">"
                                    else lv >= rv if op == ">=" else lv != rv if op == "!=" else lv == rv)
                            if not ok_c:
                                return
                        matches.append(dict(env))
                        return
                    pp, pargs = pos[idx][0], pos[idx][1]
                    for row in list(db.get(pp, ())):
                        if len(row) != len(pargs):
                            continue
                        nenv = dict(env)
                        ok = True
                        for a, rv in zip(pargs, row):
                            if is_var(a):
                                if a in nenv:
                                    if nenv[a] != rv:
                                        ok = False; break
                                else:
                                    nenv[a] = rv
                            elif a != rv:
                                ok = False; break
                        if ok:
                            match_pos(idx + 1, nenv)

                match_pos(0, {})
                if not has_agg:
                    for env in matches:
                        out_t = tuple(env[a] if is_var(a) else a for a in hargs)
                        if out_t not in db[hp]:
                            db[hp].add(out_t)
                            added = True
                else:
                    # Group matches by non-aggregate head positions!
                    groups = {}
                    for env in matches:
                        gkey = tuple(env[a] if is_var(a) else a for a in hargs if not is_agg(a))
                        groups.setdefault(gkey, []).append(env)
                    for gkey, envs in groups.items():
                        out_list = []
                        gi = 0
                        for a in hargs:
                            if not is_agg(a):
                                out_list.append(gkey[gi]); gi += 1
                            else:
                                aop, avar = a[0], a[1]
                                vals = [e[avar] if is_var(avar) else avar for e in envs]
                                if aop == "min":
                                    out_list.append(min(vals))
                                elif aop == "max":
                                    out_list.append(max(vals))
                                elif aop == "sum":
                                    out_list.append(sum(vals))
                                elif aop == "count":
                                    out_list.append(len(vals))
                        out_t = tuple(out_list)
                        if out_t not in db[hp]:
                            db[hp].add(out_t)
                            added = True
            if not added:
                break

    return [list(t) for t in sorted(db.get(query_pred, ()))]


def _py_datalog_case(cal=False):
    fn = "eval_stratified_datalog" if cal else "eval_datalog"
    if not cal:
        tests_raw = [
            # 1. Stratified negation + transitive closure
            (
                {"edge": [[1, 2], [2, 3], [3, 2], [4, 5]], "node": [[1], [2], [3], [4], [5]]},
                [
                    [["reach", ["X", "Y"]], [["edge", ["X", "Y"]]]],
                    [["reach", ["X", "Z"]], [["reach", ["X", "Y"]], ["edge", ["Y", "Z"]]]],
                    [["unreach", ["X", "Y"]], [["node", ["X"]], ["node", ["Y"]], ["not", ["reach", ["X", "Y"]]]]],
                ],
                "unreach",
            ),
            # 2. Stratified aggregates (sum + count) over multi-department sales + comparison filter!
            (
                {"sale": [["eng", "p1", 100], ["eng", "p2", 250], ["ops", "p3", 80], ["ops", "p4", 40], ["ops", "p5", 90]]},
                [
                    [["dept_tot", ["D", ["sum", "V"], ["count", "P"]]], [["sale", ["D", "P", "V"]]]],
                    [["big_dept", ["D", "T"]], [["dept_tot", ["D", "T", "C"]], [">=", "T", 200], [">=", "C", 2]]],
                ],
                "big_dept",
            ),
            # 3. Bounded-depth shortest path via arithmetic built-in + stratified `min` aggregate!
            (
                {"e": [["a", "b", 4], ["a", "c", 1], ["c", "b", 2], ["b", "d", 3], ["c", "d", 9]]},
                [
                    [["p", ["X", "Y", "W", 1]], [["e", ["X", "Y", "W"]]]],
                    [["p", ["X", "Z", "W3", "K2"]], [["p", ["X", "Y", "W1", "K"]], ["e", ["Y", "Z", "W2"]], ["<", "K", 3], ["=", "K2", ["+", "K", 1]], ["=", "W3", ["+", "W1", "W2"]]]],
                    [["best", ["X", "Y", ["min", "W"]]], [["p", ["X", "Y", "W", "K"]]]],
                ],
                "best",
            ),
            # 4. Unstratifiable cycle through NEGATION -> None!
            (
                {"a": [[1]]},
                [
                    [["p", ["X"]], [["q", ["X"]]]],
                    [["q", ["X"]], [["a", ["X"]], ["not", ["p", ["X"]]]]],
                ],
                "p",
            ),
            # 5. Unstratifiable cycle through AGGREGATE (`cost` depends on `min` of `cost`) -> None!
            (
                {"e": [[1, 2, 5]]},
                [
                    [["cost", ["X", ["min", "W"]]], [["e", ["X", "Y", "W"]]]],
                    [["cost", ["X", ["min", "W2"]]], [["e", ["X", "Y", "W1"]], ["cost", ["Y", "C"]], ["=", "W2", ["+", "W1", "C"]]]],
                ],
                "cost",
            ),
            # 6. Multi-stratum: negation -> positive recursion -> max aggregate -> comparison!
            (
                {"link": [["a", "b", 10], ["b", "c", 20], ["c", "d", 5], ["a", "x", 99]], "bad": [["x"]]},
                [
                    [["ok_e", ["U", "V", "W"]], [["link", ["U", "V", "W"]], ["not", ["bad", ["U"]]], ["not", ["bad", ["V"]]]]],
                    [["reach", ["U", "V"]], [["ok_e", ["U", "V", "W"]]]],
                    [["reach", ["U", "Z"]], [["reach", ["U", "V"]], ["ok_e", ["V", "Z", "W"]]]],
                    [["max_out", ["U", ["max", "W"]]], [["ok_e", ["U", "V", "W"]], ["reach", ["a", "V"]]]],
                ],
                "max_out",
            ),
        ]
    else:
        # 100% disjoint extreme-cal Datalog suite covering every identical language feature!
        tests_raw = [
            # 1. Stratified negation + transitive closure on disjoint graph
            (
                {"arc": [[10, 20], [20, 30], [30, 10], [40, 50], [50, 60]], "vtx": [[10], [20], [30], [40], [50], [60]]},
                [
                    [["conn", ["A", "B"]], [["arc", ["A", "B"]]]],
                    [["conn", ["A", "C"]], [["conn", ["A", "B"]], ["arc", ["B", "C"]]]],
                    [["disconn", ["A", "B"]], [["vtx", ["A"]], ["vtx", ["B"]], ["not", ["conn", ["A", "B"]]]]],
                ],
                "disconn",
            ),
            # 2. Stratified aggregates (sum + count) + filter on disjoint billing table
            (
                {"tx": [["u1", "i1", 30], ["u1", "i2", 70], ["u2", "i3", 50], ["u2", "i4", 60], ["u2", "i5", 40], ["u3", "i6", 200]]},
                [
                    [["user_agg", ["U", ["sum", "V"], ["count", "I"]]], [["tx", ["U", "I", "V"]]]],
                    [["vip", ["U", "S"]], [["user_agg", ["U", "S", "N"]], [">=", "S", 100], [">=", "N", 2]]],
                ],
                "vip",
            ),
            # 3. Bounded-depth shortest path via arithmetic + min aggregate
            (
                {"hop": [["s", "m", 5], ["s", "n", 2], ["n", "m", 1], ["m", "t", 4], ["n", "t", 12]]},
                [
                    [["walk", ["A", "B", "D", 1]], [["hop", ["A", "B", "D"]]]],
                    [["walk", ["A", "C", "D3", "H2"]], [["walk", ["A", "B", "D1", "H"]], ["hop", ["B", "C", "D2"]], ["<", "H", 3], ["=", "H2", ["+", "H", 1]], ["=", "D3", ["+", "D1", "D2"]]]],
                    [["min_dist", ["A", "B", ["min", "D"]]], [["walk", ["A", "B", "D", "H"]]]],
                ],
                "min_dist",
            ),
            # 4. Unstratifiable negation cycle -> None!
            (
                {"seed": [[7]]},
                [
                    [["r1", ["K"]], [["r2", ["K"]]]],
                    [["r2", ["K"]], [["seed", ["K"]], ["not", ["r1", ["K"]]]]],
                ],
                "r1",
            ),
            # 5. Unstratifiable aggregate cycle -> None!
            (
                {"seg": [[2, 3, 9]]},
                [
                    [["score", ["X", ["max", "W"]]], [["seg", ["X", "Y", "W"]]]],
                    [["score", ["X", ["max", "W2"]]], [["seg", ["X", "Y", "W1"]], ["score", ["Y", "S"]], ["=", "W2", ["+", "W1", "S"]]]],
                ],
                "score",
            ),
            # 6. Multi-stratum: negation -> positive recursion -> max aggregate -> comparison
            (
                {"pipe": [["r", "p", 12], ["p", "q", 18], ["q", "z", 7], ["r", "badn", 88]], "blocked": [["badn"]]},
                [
                    [["clean", ["U", "V", "W"]], [["pipe", ["U", "V", "W"]], ["not", ["blocked", ["U"]]], ["not", ["blocked", ["V"]]]]],
                    [["flow", ["U", "V"]], [["clean", ["U", "V", "W"]]]],
                    [["flow", ["U", "Z"]], [["flow", ["U", "V"]], ["clean", ["V", "Z", "W"]]]],
                    [["peak", ["U", ["max", "W"]]], [["clean", ["U", "V", "W"]], ["flow", ["r", "V"]]]],
                ],
                "peak",
            ),
        ]
    tests = [{"args": list(t), "expected": _ref_eval_datalog(*t)} for t in tests_raw]
    prompt = (
        f"Write Python function `{fn}(facts, rules, query_pred)` implementing an exact **Stratified Datalog Evaluator with Aggregates & Arithmetic Built-ins**.\n"
        "- `facts`: `dict[str, list[list[int | str]]]`.\n"
        "- `rules`: list of `[head, body]` pairs where `head = [pred, [term, ...]]` and each `body` literal is one of:\n"
        "  1. Positive atom: `[pred, [term, ...]]`\n"
        "  2. Negated atom: `['not', [pred, [term, ...]]]`\n"
        "  3. Comparison built-in: `[op, lhs, rhs]` where `op in ('<', '<=', '>', '>=', '!=', '=')` and `lhs`/`rhs` are variables, constants, or arithmetic expressions `['+'|'-'|'*', a, b]`.\n"
        "     - If `op == '='` and `lhs` is an UNBOUND variable, it binds `lhs = eval(rhs)` (processed left-to-right after positive atoms!).\n"
        "  4. Head aggregates: a term in `head` may be `[agg_op, Var]` with `agg_op in ('min', 'max', 'sum', 'count')`, grouping over all non-aggregate terms in `head` across all distinct variable bindings matching `body`! (Emit nothing for empty groups.)\n"
        "- Variables start with ASCII uppercase (`'A'..'Z'`); other strings/ints are constants.\n"
        "- **Strict Stratification:** Any cycle in the predicate dependency graph passing through EITHER a `'not'` literal OR an aggregate rule (`head` has an aggregate -> `stratum[head] > stratum[body]`) is **unstratifiable** — return `None`!\n"
        "- Otherwise evaluate stratum-by-stratum to least fixpoint and return sorted unique ground tuples (`list[list]`) for `query_pred`.\n"
        "Do NOT import `sys` or `os`. Return ONLY Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=fn, spec={"func": fn, "tests": tests})


@_reg("extreme", "py_cdcl_datalog", "python_backend", "coding_exec", "python")
def py_cdcl_datalog(r, b, d):
    return _py_cdcl_case(cal=False) if b == 0 else _py_datalog_case(cal=False)


@_reg("extreme_cal", "cal_py_cdcl_datalog", "python_backend", "coding_exec", "python")
def cal_py_cdcl_datalog(r, b, d):
    return _py_cdcl_case(cal=True) if b == 0 else _py_datalog_case(cal=True)


# =====================================================================
# SQL Family: Stateful FEFO Expiring-Lot Inventory & Full PERT Critical-Path (FS+SS)
# =====================================================================

def _sql_fefo_inventory_case(cal=False):
    t_lots = "cal_lots" if cal else "lots"
    t_ord = "cal_ship_orders" if cal else "ship_orders"
    schema = (
        f"CREATE TABLE {t_lots} ("
        "  lot_id INT PRIMARY KEY,"
        "  sku TEXT NOT NULL,"
        "  qty INT NOT NULL,"
        "  unit_cost INT NOT NULL,"
        "  exp_day INT NOT NULL"
        ");"
        f"CREATE TABLE {t_ord} ("
        "  order_id INT PRIMARY KEY,"
        "  sku TEXT NOT NULL,"
        "  req_qty INT NOT NULL,"
        "  order_day INT NOT NULL"
        ");"
    )
    ref_sql = f"""
    WITH RECURSIVE
    ol AS (
        SELECT order_id, sku, req_qty, order_day,
               ROW_NUMBER() OVER (PARTITION BY sku ORDER BY order_day ASC, order_id ASC) AS ork
        FROM {t_ord}
    ),
    ll AS (
        SELECT lot_id, sku, qty, unit_cost, exp_day,
               ROW_NUMBER() OVER (PARTITION BY sku ORDER BY exp_day ASC, lot_id ASC) AS lrk
        FROM {t_lots}
    ),
    sim(sku, ork, lrk, o_rem, l_rem, alloc_order_id, alloc_qty, alloc_cost) AS (
        SELECT o.sku, 1, 1, o.req_qty, COALESCE(l.qty, 0), NULL, 0, 0
        FROM ol o
        LEFT JOIN ll l ON l.sku = o.sku AND l.lrk = 1
        WHERE o.ork = 1
        UNION ALL
        SELECT
            s.sku,
            CASE WHEN l.exp_day > o.order_day AND s.o_rem <= s.l_rem THEN s.ork + 1 ELSE s.ork END,
            CASE WHEN l.exp_day <= o.order_day OR s.o_rem >= s.l_rem THEN s.lrk + 1 ELSE s.lrk END,
            CASE
                WHEN l.exp_day <= o.order_day THEN s.o_rem
                WHEN s.o_rem <= s.l_rem THEN COALESCE(no.req_qty, 0)
                ELSE s.o_rem - s.l_rem
            END,
            CASE
                WHEN l.exp_day <= o.order_day OR s.o_rem >= s.l_rem THEN COALESCE(nl.qty, 0)
                ELSE s.l_rem - s.o_rem
            END,
            CASE WHEN l.exp_day > o.order_day THEN o.order_id ELSE NULL END,
            CASE WHEN l.exp_day > o.order_day THEN MIN(s.o_rem, s.l_rem) ELSE 0 END,
            CASE WHEN l.exp_day > o.order_day THEN MIN(s.o_rem, s.l_rem) * l.unit_cost ELSE 0 END
        FROM sim s
        JOIN ol o ON o.sku = s.sku AND o.ork = s.ork
        JOIN ll l ON l.sku = s.sku AND l.lrk = s.lrk
        LEFT JOIN ol no ON no.sku = s.sku AND no.ork = s.ork + 1
        LEFT JOIN ll nl ON nl.sku = s.sku AND nl.lrk = s.lrk + 1
    ),
    agg AS (
        SELECT alloc_order_id AS order_id,
               SUM(alloc_qty) AS filled_qty,
               SUM(alloc_cost) AS total_cost
        FROM sim
        WHERE alloc_order_id IS NOT NULL
        GROUP BY alloc_order_id
    )
    SELECT o.order_id,
           COALESCE(a.filled_qty, 0) AS filled_qty,
           o.req_qty - COALESCE(a.filled_qty, 0) AS unfulfilled_qty,
           COALESCE(a.total_cost, 0) AS total_cost
    FROM {t_ord} o
    LEFT JOIN agg a ON a.order_id = o.order_id
    ORDER BY o.order_id ASC
    """
    if not cal:
        ds_inserts = [
            [
                # SKU A: lot 1 expires at day 5 (usable on day 4, EXPIRED on day 5!), lot 2 & 3 share exp_day=10 (tie-break lot_id ASC!)
                f"INSERT INTO {t_lots} VALUES (1,'A',10,5,5),(2,'A',6,8,10),(3,'A',8,12,10),(4,'A',5,20,20);",
                f"INSERT INTO {t_lots} VALUES (10,'B',7,30,8),(11,'B',4,40,12);",
                # Orders: O1 consumes 7 of lot 1 (3 left -> expires before O2 on day 5!);
                # O2 skips expired lot 1, consumes ALL 6 of lot 2 + 4 of lot 3 (4 left);
                # O3 takes remaining 4 of lot 3 + 5 of lot 4 -> short by 3!
                # O4 (SKU B, day 8): lot 10 expired (exp_day==order_day==8!), takes all 4 of lot 11 (exact tie!);
                # O5 (SKU C): no lots at all -> 0 filled!
                f"INSERT INTO {t_ord} VALUES (1,'A',7,4),(2,'A',10,5),(3,'A',12,6),(4,'B',4,8),(5,'C',5,2);",
            ],
            [
                f"INSERT INTO {t_lots} VALUES (1,'X',5,10,3),(2,'X',5,20,6),(3,'X',10,30,15),(4,'Y',8,7,9);",
                f"INSERT INTO {t_ord} VALUES (10,'X',5,2),(11,'X',2,5),(12,'X',6,6),(13,'X',8,7),(14,'Y',3,8),(15,'Y',6,9);",
            ],
        ]
    else:
        ds_inserts = [
            [
                f"INSERT INTO {t_lots} VALUES (1,'M',12,4,6),(2,'M',5,9,11),(3,'M',9,15,11),(4,'M',4,25,18);",
                f"INSERT INTO {t_lots} VALUES (10,'N',6,22,7),(11,'N',5,35,14);",
                f"INSERT INTO {t_ord} VALUES (1,'M',8,5),(2,'M',9,6),(3,'M',10,7),(4,'N',5,7),(5,'Z',3,1);",
            ],
            [
                f"INSERT INTO {t_lots} VALUES (1,'P',6,11,4),(2,'P',4,19,8),(3,'P',9,27,16),(4,'Q',7,6,10);",
                f"INSERT INTO {t_ord} VALUES (20,'P',6,3),(21,'P',3,6),(22,'P',5,8),(23,'P',7,9),(24,'Q',4,9),(25,'Q',5,10);",
            ],
        ]
    datasets = []
    for ins in ds_inserts:
        conn = sqlite3.connect(":memory:")
        conn.executescript(schema)
        for st in ins:
            conn.execute(st)
        exp = [list(row) for row in conn.execute(ref_sql)]
        conn.close()
        datasets.append({"inserts": ins, "expected": exp})

    prompt = (
        "SQLite tables:\n"
        f"- `{t_lots}(lot_id INT, sku TEXT, qty INT, unit_cost INT, exp_day INT)`\n"
        f"- `{t_ord}(order_id INT, sku TEXT, req_qty INT, order_day INT)`\n"
        "Write ONE `WITH RECURSIVE` SQL query performing **Stateful Multi-Order Expiring-Lot FEFO (First-Expiring-First-Out) Inventory Allocation**:\n"
        "1. Within each `sku`, process orders sequentially in `(order_day ASC, order_id ASC)` order (orders for a SKU have non-decreasing `order_day`).\n"
        "2. Within each `sku`, consume lots strictly in FEFO order `(exp_day ASC, lot_id ASC)`.\n"
        "3. **Expiry rule:** A lot is usable for an order iff `lot.exp_day > ord.order_day` (if `lot.exp_day <= ord.order_day`, the lot is expired and MUST be skipped!).\n"
        "4. **Stateful depletion across orders:** Units consumed by an earlier order are permanently deducted from that lot before subsequent orders run; a partially consumed lot remains available to later orders as long as it has not expired.\n"
        "5. If usable inventory for a SKU runs out mid-order (or no usable lots exist for that SKU), fill as much as available (`filled_qty`, possibly `0`) and record `unfulfilled_qty = req_qty - filled_qty`.\n"
        "6. Return `(order_id, filled_qty, unfulfilled_qty, total_cost)` ordered by `order_id ASC`, where `total_cost = SUM(allocated_units * lot.unit_cost)` (`0` if `filled_qty = 0`).\n"
        "Return ONLY SQL."
    )
    return dict(kind="sql_exec", prompt=prompt, gold="SELECT",
                spec={"schema": schema, "datasets": datasets, "ordered": True})


def _sql_pert_cpm_case(cal=False):
    t_tasks = "cal_tasks" if cal else "tasks"
    t_deps = "cal_deps" if cal else "deps"
    schema = (
        f"CREATE TABLE {t_tasks} (task_id TEXT PRIMARY KEY, duration INT NOT NULL);"
        f"CREATE TABLE {t_deps} (pred_id TEXT NOT NULL, succ_id TEXT NOT NULL, dep_type TEXT NOT NULL, lag INT NOT NULL);"
    )
    ref_sql = f"""
    WITH RECURSIVE
    fwd(task_id, es) AS (
        SELECT task_id, 0 FROM {t_tasks}
        UNION
        SELECT d.succ_id,
               CASE d.dep_type
                    WHEN 'FS' THEN f.es + tp.duration + d.lag
                    WHEN 'SS' THEN f.es + d.lag
                    WHEN 'FF' THEN f.es + tp.duration + d.lag - ts.duration
                    WHEN 'SF' THEN f.es + d.lag - ts.duration
               END
        FROM fwd f
        JOIN {t_tasks} tp ON tp.task_id = f.task_id
        JOIN {t_deps} d ON d.pred_id = f.task_id
        JOIN {t_tasks} ts ON ts.task_id = d.succ_id
    ),
    fwd_agg AS (
        SELECT t.task_id, t.duration, MAX(f.es) AS es, MAX(f.es) + t.duration AS ef
        FROM {t_tasks} t
        JOIN fwd f ON f.task_id = t.task_id
        GROUP BY t.task_id, t.duration
    ),
    proj AS (
        SELECT MAX(ef) AS p_end FROM fwd_agg
    ),
    bwd(task_id, ls) AS (
        SELECT t.task_id, p.p_end - t.duration FROM {t_tasks} t CROSS JOIN proj p
        UNION
        SELECT d.pred_id,
               CASE d.dep_type
                    WHEN 'FS' THEN b.ls - d.lag - tp.duration
                    WHEN 'SS' THEN b.ls - d.lag
                    WHEN 'FF' THEN b.ls + ts.duration - d.lag - tp.duration
                    WHEN 'SF' THEN b.ls + ts.duration - d.lag
               END
        FROM bwd b
        JOIN {t_deps} d ON d.succ_id = b.task_id
        JOIN {t_tasks} tp ON tp.task_id = d.pred_id
        JOIN {t_tasks} ts ON ts.task_id = d.succ_id
    ),
    bwd_agg AS (
        SELECT t.task_id, MIN(b.ls) AS ls, MIN(b.ls) + t.duration AS lf
        FROM {t_tasks} t
        JOIN bwd b ON b.task_id = t.task_id
        GROUP BY t.task_id, t.duration
    )
    SELECT f.task_id, f.es, f.ef, b.ls, b.lf,
           (b.ls - f.es) AS total_float,
           CASE WHEN b.ls = f.es THEN 1 ELSE 0 END AS is_critical
    FROM fwd_agg f
    JOIN bwd_agg b ON b.task_id = f.task_id
    ORDER BY f.task_id ASC
    """
    if not cal:
        ds_inserts = [
            [
                # DAG exercising ALL 4 precedence types: FS, SS, FF, SF with positive & negative lags!
                f"INSERT INTO {t_tasks} VALUES ('A',4),('B',10),('C',5),('D',3),('E',6),('F',4);",
                f"INSERT INTO {t_deps} VALUES ('A','B','SS',2),('A','C','FS',0),('B','D','FF',3),('C','D','FS',0),('B','E','SF',14),('D','F','FS',1),('E','F','FF',2);",
            ],
            [
                # Multi-component DAG with isolated task Z, negative FS lead (-1), FF, SF, and dual parallel constraints!
                f"INSERT INTO {t_tasks} VALUES ('T1',6),('T2',4),('T3',8),('T4',5),('T5',3),('Z',7);",
                f"INSERT INTO {t_deps} VALUES ('T1','T2','SS',4),('T1','T2','FS',-1),('T2','T4','FF',5),('T1','T3','FS',0),('T3','T5','SF',15),('T4','T5','FS',0);",
            ],
        ]
    else:
        ds_inserts = [
            [
                f"INSERT INTO {t_tasks} VALUES ('P1',5),('P2',9),('P3',4),('P4',4),('P5',7),('P6',3);",
                f"INSERT INTO {t_deps} VALUES ('P1','P2','SS',3),('P1','P3','FS',0),('P2','P4','FF',4),('P3','P4','FS',0),('P2','P5','SF',15),('P4','P6','FS',1),('P5','P6','FF',2);",
            ],
            [
                f"INSERT INTO {t_tasks} VALUES ('J1',7),('J2',5),('J3',6),('J4',4),('J5',4),('K0',9);",
                f"INSERT INTO {t_deps} VALUES ('J1','J2','SS',5),('J1','J2','FS',-1),('J2','J4','FF',6),('J1','J3','FS',0),('J3','J5','SF',16),('J4','J5','FS',0);",
            ],
        ]
    datasets = []
    for ins in ds_inserts:
        conn = sqlite3.connect(":memory:")
        conn.executescript(schema)
        for st in ins:
            conn.execute(st)
        exp = [list(row) for row in conn.execute(ref_sql)]
        conn.close()
        datasets.append({"inserts": ins, "expected": exp})

    prompt = (
        "SQLite tables (guaranteed acyclic project DAG):\n"
        f"- `{t_tasks}(task_id TEXT PRIMARY KEY, duration INT)`\n"
        f"- `{t_deps}(pred_id TEXT, succ_id TEXT, dep_type TEXT, lag INT)` where `dep_type IN ('FS', 'SS', 'FF', 'SF')` (`lag` may be positive, zero, or negative lead!).\n"
        "Write ONE `WITH RECURSIVE` SQL query computing the **full PERT Critical-Path Schedule** `(task_id, es, ef, ls, lf, total_float, is_critical)` for EVERY task:\n"
        "1. **Forward Pass (Earliest Start `es`, Earliest Finish `ef`):**\n"
        "   - Every task has `es >= 0` (`es = 0` if it has no predecessors).\n"
        "   - For every edge `(pred -> succ, dep_type, lag)` (with `ef(x) = es(x) + duration(x)`):\n"
        "     - `'FS'` (Finish-to-Start): `es(succ) >= ef(pred) + lag`\n"
        "     - `'SS'` (Start-to-Start): `es(succ) >= es(pred) + lag`\n"
        "     - `'FF'` (Finish-to-Finish): `ef(succ) >= ef(pred) + lag`\n"
        "     - `'SF'` (Start-to-Finish): `ef(succ) >= es(pred) + lag`\n"
        "   - Take the tightest (maximum) lower bound for `es(t)` across all paths; `ef(t) = es(t) + duration(t)`.\n"
        "2. **Project Finish `P = MAX(ef)`** across all tasks.\n"
        "3. **Backward Pass (Latest Start `ls`, Latest Finish `lf`):**\n"
        "   - Every task must finish on or before `P`: `lf(t) <= P` (with `lf(x) = ls(x) + duration(x)`).\n"
        "   - Every outgoing edge `(pred -> succ, dep_type, lag)` must hold for `(ls, lf)`.\n"
        "   - Take the tightest (minimum) upper bound for `ls(t)`; `lf(t) = ls(t) + duration(t)`.\n"
        "4. `total_float = ls - es`, and `is_critical = 1` if `total_float = 0` else `0`.\n"
        "5. Return `(task_id, es, ef, ls, lf, total_float, is_critical)` ordered by `task_id ASC`.\n"
        "Return ONLY SQL."
    )
    return dict(kind="sql_exec", prompt=prompt, gold="SELECT",
                spec={"schema": schema, "datasets": datasets, "ordered": True})


@_reg("extreme", "sql_temporal_graph", "sql_data_analytics", "coding_exec", "sql")
def sql_temporal_graph(r, b, d):
    return _sql_fefo_inventory_case(cal=False) if b == 0 else _sql_pert_cpm_case(cal=False)


@_reg("extreme_cal", "cal_sql_temporal_graph", "sql_data_analytics", "coding_exec", "sql")
def cal_sql_temporal_graph(r, b, d):
    return _sql_fefo_inventory_case(cal=True) if b == 0 else _sql_pert_cpm_case(cal=True)
