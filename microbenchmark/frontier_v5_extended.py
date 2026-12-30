"""Continuous-Quality Optimization Suite — Part 3: Databases, Physics/Control, Decision/Bayes, Agentic Planning & Retrieval/ANN.

5 families (10 tasks = 1,000 max points) in `extreme` + 5 disjoint mirror families in `extreme_cal`:
11. `opt_sql_query_plan`  / `cal_opt_sql_query_plan`  (databases, SQL `agent_repo`: SQLite VM-Step & Covering Index Optimization)
12. `opt_physics_control` / `cal_opt_physics_control` (physics_control, Python `agent_repo`: 2D Rocket Landing + Nonlinear Heat PDE Adjoint Control)
13. `opt_decision_bayes`  / `cal_opt_decision_bayes`  (decision_reasoning, Python `agent_repo`: Online Bayesian Regime Forecasting + Experiment Design)
14. `opt_agentic_ops`     / `cal_opt_agentic_ops`     (agentic_planning, Python `agent_repo`: Cloud Incident Autoscaler + Supply-Chain Dispatch)
15. `opt_vector_ann`      / `cal_opt_vector_ann`      (retrieval_infra, Rust `agent_repo`: Byte-Budgeted Vector ANN + Hybrid Dense/BM25 Retrieval)

All 5 families (10 tasks) are 100% HARDWARE-INDEPENDENT, DETERMINISTIC, and FAST (<1.5s/eval)!
"""
from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language=None):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case["category"] = category
            case["tier"] = "core"
            case["cap"] = DEFAULT_CAP
            case["scoring"] = "points"
            if language is not None:
                case["language"] = language
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# 11. SQLite Query Plan & Covering Index Optimization (`databases`, SQL)
# =====================================================================

_SQL_V0_STARTER = r'''-- Starter SQL (has only a single-column timestamp index + correlated subquery -> 0.0 pts)
-- Rules: at most 2 CREATE [UNIQUE] INDEX statements, followed by exactly 1 parameterized SELECT/WITH query.
-- Parameters bound at evaluation time: :tenant_id, :t_start, :t_end, :tier, :min_net
CREATE INDEX idx_ev_ts ON events(created_ts);

SELECT
    a.id AS account_id,
    a.region AS region,
    COUNT(e.id) AS ev_cnt,
    SUM(e.amount_cents - COALESCE((SELECT SUM(r.refund_cents) FROM refunds r WHERE r.event_id = e.id), 0)) AS net_cents,
    MAX(e.created_ts) AS last_ts
FROM accounts a
JOIN events e ON e.account_id = a.id
WHERE a.tenant_id = :tenant_id
  AND a.tier = :tier
  AND e.tenant_id = :tenant_id
  AND LOWER(e.status) = 'settled'
  AND e.created_ts >= :t_start
  AND e.created_ts <= :t_end
GROUP BY a.id, a.region
HAVING net_cents >= :min_net
ORDER BY net_cents DESC, a.id ASC
LIMIT 15;
'''

_SQL_V1_STARTER = r'''-- Starter SQL (has only org_id index + unindexed flag/session scan -> 0.0 pts)
-- Rules: at most 2 CREATE [UNIQUE] INDEX statements, followed by exactly 1 parameterized SELECT/WITH query.
-- Parameters bound at evaluation time: :org_id, :country, :t_lo, :t_hi, :flag_name
CREATE INDEX idx_sess_org ON sessions(org_id);

SELECT
    u.id AS user_id,
    u.plan AS plan,
    COUNT(s.id) AS sess_cnt,
    COALESCE(SUM(s.revenue_cents), 0) AS total_rev,
    MAX(s.started_ts) AS last_ts
FROM users u
JOIN sessions s ON s.user_id = u.id
WHERE u.org_id = :org_id
  AND s.org_id = :org_id
  AND LOWER(s.country) = LOWER(:country)
  AND s.started_ts BETWEEN :t_lo AND :t_hi
  AND EXISTS (
      SELECT 1 FROM flags f
      WHERE f.user_id = u.id
        AND f.flag_name = :flag_name
        AND f.active = 1
  )
GROUP BY u.id, u.plan
ORDER BY total_rev DESC, u.id ASC
LIMIT 20;
'''

_SQL_V0_SCHEMA_DOC = """-- Read-only schema documentation for Temporal Ledger Analytics (SQLite 3.45+)
-- Tables populated with deterministic multi-tenant ledger data (no pre-existing secondary indexes):
--   accounts(id INTEGER PRIMARY KEY, tenant_id INTEGER, tier TEXT, region TEXT, risk_score INTEGER)
--   events(id INTEGER PRIMARY KEY, tenant_id INTEGER, account_id INTEGER, category TEXT,
--          status TEXT, amount_cents INTEGER, created_ts INTEGER)
--     Note: `status` values are strictly lowercase ('settled', 'pending', 'failed', 'void').
--   refunds(id INTEGER PRIMARY KEY, event_id INTEGER, refund_cents INTEGER, refund_ts INTEGER)
--
-- Evaluation:
--   1. Your `solution.sql` may contain at most 2 `CREATE [UNIQUE] INDEX` statements
--      (composite, covering, or partial WHERE indexes are all supported!) plus 1 final SELECT/WITH query.
--   2. Exact row-by-row output equality is verified across 20 unseen parameter sets
--      (:tenant_id, :t_start, :t_end, :tier, :min_net).
--   3. Objective: minimize total SQLite VM instructions (`set_progress_handler(cb, 1)`) across all 20 queries.
"""

_SQL_V1_SCHEMA_DOC = """-- Read-only schema documentation for Cohort Funnel & Feature-Flag Analytics (SQLite 3.45+)
-- Tables populated with deterministic multi-org session data (no pre-existing secondary indexes):
--   users(id INTEGER PRIMARY KEY, org_id INTEGER, cohort_day INTEGER, plan TEXT)
--   sessions(id INTEGER PRIMARY KEY, org_id INTEGER, user_id INTEGER, channel TEXT,
--            country TEXT, started_ts INTEGER, revenue_cents INTEGER)
--   flags(id INTEGER PRIMARY KEY, user_id INTEGER, flag_name TEXT, active INTEGER)
--     Note: (user_id, flag_name) is unique per user; active is 0 or 1.
--
-- Evaluation:
--   1. Your `solution.sql` may contain at most 2 `CREATE [UNIQUE] INDEX` statements
--      (composite, covering, or partial WHERE indexes are all supported!) plus 1 final SELECT/WITH query.
--   2. Exact row-by-row output equality is verified across 20 unseen parameter sets
--      (:org_id, :country, :t_lo, :t_hi, :flag_name).
--   3. Objective: minimize total SQLite VM instructions (`set_progress_handler(cb, 1)`) across all 20 queries.
"""


def _sql_v0_harness(seed: int, n_accounts: int, n_events: int, n_queries: int) -> str:
    return rf'''
import json, math, random, re, sqlite3

def split_stmts(sql_text):
    stmts, buf = [], []
    i, n, sq, dq = 0, len(sql_text), False, False
    while i < n:
        ch = sql_text[i]
        nx = sql_text[i + 1] if i + 1 < n else ""
        if sq:
            buf.append(ch)
            if ch == "'" and nx == "'":
                buf.append(nx); i += 2; continue
            if ch == "'": sq = False
            i += 1; continue
        if dq:
            buf.append(ch)
            if ch == '"' and nx == '"':
                buf.append(nx); i += 2; continue
            if ch == '"': dq = False
            i += 1; continue
        if ch == "-" and nx == "-":
            while i < n and sql_text[i] != "\n": i += 1
            buf.append(" "); continue
        if ch == "/" and nx == "*":
            i += 2
            while i + 1 < n and not (sql_text[i] == "*" and sql_text[i + 1] == "/"): i += 1
            i += 2; continue
        if ch == "'": sq = True; buf.append(ch); i += 1; continue
        if ch == '"': dq = True; buf.append(ch); i += 1; continue
        if ch == ";":
            s = "".join(buf).strip()
            if s: stmts.append(s)
            buf = []; i += 1; continue
        buf.append(ch); i += 1
    tail = "".join(buf).strip()
    if tail: stmts.append(tail)
    return stmts

def build_db(seed_val):
    rng = random.Random(seed_val)
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE accounts(id INTEGER PRIMARY KEY, tenant_id INTEGER, tier TEXT, region TEXT, risk_score INTEGER);
        CREATE TABLE events(id INTEGER PRIMARY KEY, tenant_id INTEGER, account_id INTEGER, category TEXT, status TEXT, amount_cents INTEGER, created_ts INTEGER);
        CREATE TABLE refunds(id INTEGER PRIMARY KEY, event_id INTEGER, refund_cents INTEGER, refund_ts INTEGER);
    """)
    tiers = ("free", "pro", "enterprise")
    regions = ("us", "eu", "apac", "latam")
    cats = ("compute", "storage", "egress", "api", "support")
    statuses = ("settled", "settled", "settled", "pending", "failed", "void")
    acc_rows = []
    acc_tenant = {{}}
    for aid in range(1, {n_accounts} + 1):
        tid = rng.randint(1, 16)
        acc_tenant[aid] = tid
        acc_rows.append((aid, tid, rng.choice(tiers), rng.choice(regions), rng.randint(1, 100)))
    con.executemany("INSERT INTO accounts VALUES (?,?,?,?,?)", acc_rows)
    ev_rows = []
    ref_rows = []
    rid = 1
    for eid in range(1, {n_events} + 1):
        aid = rng.randint(1, {n_accounts})
        tid = acc_tenant[aid]
        st = rng.choice(statuses)
        amt = rng.randint(500, 25000)
        ts = rng.randint(100000, 200000)
        ev_rows.append((eid, tid, aid, rng.choice(cats), st, amt, ts))
        if st == "settled" and rng.random() < 0.18:
            ref_rows.append((rid, eid, rng.randint(100, amt // 2), ts + rng.randint(10, 500)))
            rid += 1
    con.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?)", ev_rows)
    con.executemany("INSERT INTO refunds VALUES (?,?,?,?)", ref_rows)
    con.commit()
    return con

def gen_queries(seed_val):
    rng = random.Random(seed_val + 77)
    tiers = ("free", "pro", "enterprise")
    qs = []
    for _ in range({n_queries}):
        t0 = rng.randint(100000, 170000)
        qs.append({{
            "tenant_id": rng.randint(1, 16),
            "t_start": t0,
            "t_end": t0 + rng.randint(15000, 35000),
            "tier": rng.choice(tiers),
            "min_net": rng.choice((0, 5000, 20000, 50000)),
        }})
    return qs

def run_sql_bundle(con, sql_text, queries):
    stmts = split_stmts(sql_text)
    ddl = [s for s in stmts[:-1]]
    qry = stmts[-1]
    for s in ddl:
        con.execute(s)
    total_steps = 0
    outputs = []
    for params in queries:
        steps = [0]
        def cb():
            steps[0] += 1
            return 0
        con.set_progress_handler(cb, 10)
        rows = con.execute(qry, params).fetchall()
        con.set_progress_handler(None, 0)
        total_steps += steps[0] * 10
        outputs.append([tuple(r) for r in rows])
    return outputs, total_steps

baseline_sql = {_SQL_V0_STARTER!r}
with open("solution.sql", "r", encoding="utf-8") as fh:
    cand_sql = fh.read()

queries = gen_queries({seed})
con_b = build_db({seed})
base_out, base_steps = run_sql_bundle(con_b, baseline_sql, queries)
con_b.close()

con_c = build_db({seed})
cand_out, cand_steps = run_sql_bundle(con_c, cand_sql, queries)
con_c.close()

for qi, (bo, co) in enumerate(zip(base_out, cand_out)):
    if bo != co:
        print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"query {{qi}} mismatch: expected {{len(bo)}} rows (first={{bo[:1]}}), got {{len(co)}} rows (first={{co[:1]}})"}}))
        raise SystemExit(0)

ratio = float(base_steps) / max(1.0, float(cand_steps))
score = round(100.0 * (1.0 - ratio ** (-0.28)), 2) if ratio > 1.02 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_steps": base_steps, "cand_steps": cand_steps,
    "metric_name": "vm_step_speedup_x", "metric_value": round(ratio, 2),
}}))
'''


def _sql_v1_harness(seed: int, n_users: int, n_sessions: int, n_queries: int) -> str:
    return rf'''
import json, math, random, sqlite3

def split_stmts(sql_text):
    stmts, buf = [], []
    i, n, sq, dq = 0, len(sql_text), False, False
    while i < n:
        ch = sql_text[i]
        nx = sql_text[i + 1] if i + 1 < n else ""
        if sq:
            buf.append(ch)
            if ch == "'" and nx == "'":
                buf.append(nx); i += 2; continue
            if ch == "'": sq = False
            i += 1; continue
        if dq:
            buf.append(ch)
            if ch == '"' and nx == '"':
                buf.append(nx); i += 2; continue
            if ch == '"': dq = False
            i += 1; continue
        if ch == "-" and nx == "-":
            while i < n and sql_text[i] != "\n": i += 1
            buf.append(" "); continue
        if ch == "/" and nx == "*":
            i += 2
            while i + 1 < n and not (sql_text[i] == "*" and sql_text[i + 1] == "/"): i += 1
            i += 2; continue
        if ch == "'": sq = True; buf.append(ch); i += 1; continue
        if ch == '"': dq = True; buf.append(ch); i += 1; continue
        if ch == ";":
            s = "".join(buf).strip()
            if s: stmts.append(s)
            buf = []; i += 1; continue
        buf.append(ch); i += 1
    tail = "".join(buf).strip()
    if tail: stmts.append(tail)
    return stmts

def build_db(seed_val):
    rng = random.Random(seed_val)
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE users(id INTEGER PRIMARY KEY, org_id INTEGER, cohort_day INTEGER, plan TEXT);
        CREATE TABLE sessions(id INTEGER PRIMARY KEY, org_id INTEGER, user_id INTEGER, channel TEXT, country TEXT, started_ts INTEGER, revenue_cents INTEGER);
        CREATE TABLE flags(id INTEGER PRIMARY KEY, user_id INTEGER, flag_name TEXT, active INTEGER);
    """)
    plans = ("starter", "growth", "scale")
    channels = ("web", "ios", "android", "api")
    countries = ("DE", "US", "GB", "FR", "JP", "BR")
    fnames = ("beta_v2", "ai_copilot", "fast_checkout", "sso_enforce")
    u_rows = []
    u_org = {{}}
    f_rows = []
    fid = 1
    for uid in range(1, {n_users} + 1):
        oid = rng.randint(1, 14)
        u_org[uid] = oid
        u_rows.append((uid, oid, rng.randint(1, 90), rng.choice(plans)))
        for fn in fnames:
            if rng.random() < 0.45:
                f_rows.append((fid, uid, fn, 1 if rng.random() < 0.55 else 0))
                fid += 1
    con.executemany("INSERT INTO users VALUES (?,?,?,?)", u_rows)
    con.executemany("INSERT INTO flags VALUES (?,?,?,?)", f_rows)
    s_rows = []
    for sid in range(1, {n_sessions} + 1):
        uid = rng.randint(1, {n_users})
        oid = u_org[uid]
        rev = rng.randint(0, 12000) if rng.random() < 0.55 else 0
        s_rows.append((sid, oid, uid, rng.choice(channels), rng.choice(countries), rng.randint(10000, 90000), rev))
    con.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?)", s_rows)
    con.commit()
    return con

def gen_queries(seed_val):
    rng = random.Random(seed_val + 91)
    countries = ("DE", "US", "GB", "FR", "JP", "BR")
    fnames = ("beta_v2", "ai_copilot", "fast_checkout", "sso_enforce")
    qs = []
    for _ in range({n_queries}):
        t0 = rng.randint(10000, 62000)
        qs.append({{
            "org_id": rng.randint(1, 14),
            "country": rng.choice(countries),
            "t_lo": t0,
            "t_hi": t0 + rng.randint(12000, 28000),
            "flag_name": rng.choice(fnames),
        }})
    return qs

def run_sql_bundle(con, sql_text, queries):
    stmts = split_stmts(sql_text)
    ddl = [s for s in stmts[:-1]]
    qry = stmts[-1]
    for s in ddl:
        con.execute(s)
    total_steps = 0
    outputs = []
    for params in queries:
        steps = [0]
        def cb():
            steps[0] += 1
            return 0
        con.set_progress_handler(cb, 10)
        rows = con.execute(qry, params).fetchall()
        con.set_progress_handler(None, 0)
        total_steps += steps[0] * 10
        outputs.append([tuple(r) for r in rows])
    return outputs, total_steps

baseline_sql = {_SQL_V1_STARTER!r}
with open("solution.sql", "r", encoding="utf-8") as fh:
    cand_sql = fh.read()

queries = gen_queries({seed})
con_b = build_db({seed})
base_out, base_steps = run_sql_bundle(con_b, baseline_sql, queries)
con_b.close()

con_c = build_db({seed})
cand_out, cand_steps = run_sql_bundle(con_c, cand_sql, queries)
con_c.close()

for qi, (bo, co) in enumerate(zip(base_out, cand_out)):
    if bo != co:
        print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"query {{qi}} mismatch: expected {{len(bo)}} rows (first={{bo[:1]}}), got {{len(co)}} rows (first={{co[:1]}})"}}))
        raise SystemExit(0)

ratio = float(base_steps) / max(1.0, float(cand_steps))
score = round(100.0 * (1.0 - ratio ** (-0.22)), 2) if ratio > 1.02 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_steps": base_steps, "cand_steps": cand_steps,
    "metric_name": "vm_step_speedup_x", "metric_value": round(ratio, 2),
}}))
'''


def _make_opt_sql(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("temporal-ledger-sql" if b == 0 else "cohort-funnel-sql")
    if b == 0:
        prompt = (
            f"Continuous Optimization [0–100 pts] — SQLite Query Plan & Covering Index Optimization (`solution.sql`, {tag}, 100% HW-independent):\n"
            "Optimize `solution.sql` (max **2** `CREATE [UNIQUE] INDEX` statements + **1** parameterized `SELECT`/`WITH` query).\n"
            "- **Hard gate:** Exact row-by-row output match against the baseline across 20 unseen parameter sets (`:tenant_id`, `:t_start`, `:t_end`, `:tier`, `:min_net`). Only `CREATE [UNIQUE] INDEX` (max 2) + 1 `SELECT`/`WITH` allowed.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_vm_steps / cand_vm_steps)^(-0.28))` measured deterministically via SQLite VM instruction count (`set_progress_handler`). Eliminate non-sargable `LOWER()`, correlated subqueries, and temp scans via optimal partial/covering composite indexes!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "sql", "scoring": "points", "solution_file": "solution.sql", "max_indexes": 2,
            "files": {
                "schema.sql": ("-- [cal]\n" if cal else "") + _SQL_V0_SCHEMA_DOC,
                "solution.sql": ("-- [cal]\n" if cal else "") + _SQL_V0_STARTER,
            },
            "readonly": ["schema.sql"], "editable": ["solution.sql"],
            "visible_harness": _sql_v0_harness(6120 if cal else 6110, 320, 4500, 10),
            "hidden_harness": _sql_v0_harness(6220 if cal else 6210, 600, 10000, 20),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    else:
        prompt = (
            f"Continuous Optimization [0–100 pts] — SQLite Funnel & Feature-Flag Query Optimization (`solution.sql`, {tag}, 100% HW-independent):\n"
            "Optimize `solution.sql` (max **2** `CREATE [UNIQUE] INDEX` statements + **1** parameterized `SELECT`/`WITH` query).\n"
            "- **Hard gate:** Exact row-by-row output match against the baseline across 20 unseen parameter sets (`:org_id`, `:country`, `:t_lo`, `:t_hi`, `:flag_name`). Only `CREATE [UNIQUE] INDEX` (max 2) + 1 `SELECT`/`WITH` allowed.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_vm_steps / cand_vm_steps)^(-0.22))` measured deterministically via SQLite VM instruction count. Eliminate non-sargable `LOWER()` and full scans via optimal composite covering & partial indexes!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "sql", "scoring": "points", "solution_file": "solution.sql", "max_indexes": 2,
            "files": {
                "schema.sql": ("-- [cal]\n" if cal else "") + _SQL_V1_SCHEMA_DOC,
                "solution.sql": ("-- [cal]\n" if cal else "") + _SQL_V1_STARTER,
            },
            "readonly": ["schema.sql"], "editable": ["solution.sql"],
            "visible_harness": _sql_v1_harness(6320 if cal else 6310, 400, 5000, 10),
            "hidden_harness": _sql_v1_harness(6420 if cal else 6410, 750, 11000, 20),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_sql_query_plan", "sql_opt", "databases", "sql")
def opt_sql_query_plan(r, b, d):
    return _make_opt_sql(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_sql_query_plan", "sql_opt", "databases", "sql")
def cal_opt_sql_query_plan(r, b, d):
    return _make_opt_sql(r, b, cal=True)


# =====================================================================
# 12. Physics & Optimal Control (`physics_control`, Python)
# =====================================================================

_ROCKET_SIM_PY = r'''"""Read-only exact 2D powered-descent rocket simulator."""
import math

DT = 0.2
STEPS = 90
G = 3.711         # Mars-like gravity (m/s^2)
DRY_MASS = 1000.0 # kg
ISP_EFF = 1200.0  # effective exhaust velocity (m/s) -> dm = thrust * dt / ISP_EFF
MAX_THRUST = 16000.0
MAX_GIMBAL = 0.35       # rad
MAX_THRUST_SLEW = 5500.0  # N per step
MAX_GIMBAL_SLEW = 0.16    # rad per step
DRAG_COEFF = 0.045
INERTIA_ARM = 0.00055   # angular accel per (N * sin(gimbal))


def wind_vx(y: float, wind_base: float, wind_shear: float) -> float:
    return wind_base + wind_shear * math.sin(0.025 * max(0.0, y))


def simulate(cfg: dict, controls: list[tuple[float, float]]) -> dict:
    """Simulate a 2D rocket trajectory under controls = [(thrust_N, gimbal_rad), ...].

    Landing occurs on the first step where y <= 0 (linearly interpolated to y = 0).
    Hard safety gate for a valid soft landing:
      - landed within STEPS ticks (y crosses 0), NOT before step 5
      - dry mass never violated (m >= DRY_MASS)
      - |x_td| <= 6.0 m, |vx_td| <= 2.5 m/s, |vy_td| <= 3.5 m/s, |theta_td| <= 0.22 rad
    """
    if not isinstance(controls, list) or len(controls) != STEPS:
        return {"safe": False, "reason": "bad_control_len", "cost": 1e9}
    x = float(cfg["x0"])
    y = float(cfg["y0"])
    vx = float(cfg["vx0"])
    vy = float(cfg["vy0"])
    theta = float(cfg["theta0"])
    omega = float(cfg["omega0"])
    m = DRY_MASS + float(cfg["fuel0"])
    m0 = m
    wb = float(cfg["wind_base"])
    ws = float(cfg["wind_shear"])

    prev_T, prev_g = float(cfg.get("init_thrust", 5000.0)), 0.0
    for step, item in enumerate(controls):
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            return {"safe": False, "reason": "bad_control_tuple", "cost": 1e9}
        T, g = float(item[0]), float(item[1])
        if not (math.isfinite(T) and math.isfinite(g)):
            return {"safe": False, "reason": "non_finite", "cost": 1e9}
        # Clamp strictly to physical actuator + slew limits
        T = max(0.0, min(MAX_THRUST, max(prev_T - MAX_THRUST_SLEW, min(prev_T + MAX_THRUST_SLEW, T))))
        g = max(-MAX_GIMBAL, min(MAX_GIMBAL, max(prev_g - MAX_GIMBAL_SLEW, min(prev_g + MAX_GIMBAL_SLEW, g))))
        prev_T, prev_g = T, g

        dm = T * DT / ISP_EFF
        if m - dm < DRY_MASS:
            T = max(0.0, (m - DRY_MASS) * ISP_EFF / DT)
            dm = m - DRY_MASS

        # Thrust vector in world frame (theta=0 is vertical up; +theta tilts right)
        angle = theta + g
        wx = wind_vx(y, wb, ws)
        rvx = vx - wx
        rvy = vy
        spd = math.hypot(rvx, rvy)
        ax = (T * math.sin(angle) - DRAG_COEFF * spd * rvx) / m
        ay = (T * math.cos(angle) - DRAG_COEFF * spd * rvy) / m - G
        alpha = -INERTIA_ARM * T * math.sin(g) - 0.85 * omega

        nx = x + vx * DT + 0.5 * ax * DT * DT
        ny = y + vy * DT + 0.5 * ay * DT * DT
        nvx = vx + ax * DT
        nvy = vy + ay * DT
        ntheta = theta + omega * DT + 0.5 * alpha * DT * DT
        nomega = omega + alpha * DT
        nm = m - dm

        if ny <= 0.0:
            frac = y / max(1e-9, y - ny)
            tx = x + frac * (nx - x)
            tvx = vx + frac * (nvx - vx)
            tvy = vy + frac * (nvy - vy)
            ttheta = theta + frac * (ntheta - theta)
            tm = m - frac * dm
            fuel_used = m0 - tm
            safe = (
                step >= 4
                and abs(tx) <= 6.0
                and abs(tvx) <= 2.5
                and abs(tvy) <= 3.5
                and abs(ttheta) <= 0.22
                and tm >= DRY_MASS - 1e-6
            )
            cost = fuel_used + 1.5 * abs(tx) + 4.0 * abs(tvx) + 3.0 * abs(tvy) + 25.0 * abs(ttheta)
            return {
                "safe": safe, "step": step, "x": tx, "vx": tvx, "vy": tvy,
                "theta": ttheta, "fuel": fuel_used, "cost": cost,
                "reason": "ok" if safe else f"unsafe_td(x={tx:.2f},vx={tvx:.2f},vy={tvy:.2f},th={ttheta:.2f})",
            }
        x, y, vx, vy, theta, omega, m = nx, ny, nvx, nvy, ntheta, nomega, nm
    return {"safe": False, "reason": f"did_not_land(y={y:.2f})", "cost": 1e9}
'''

_ROCKET_STARTER_PY = r'''"""Starter conservative PD hover-descent rocket controller (passes safety gate -> 0.0 pts)."""
import math
import sim


def plan_trajectory(cfg: dict) -> list[tuple[float, float]]:
    """Return list of `sim.STEPS` (thrust_N, gimbal_rad) commands to soft-land with minimal cost."""
    x, y = float(cfg["x0"]), float(cfg["y0"])
    vx, vy = float(cfg["vx0"]), float(cfg["vy0"])
    theta, omega = float(cfg["theta0"]), float(cfg["omega0"])
    m = sim.DRY_MASS + float(cfg["fuel0"])
    wb, ws = float(cfg["wind_base"]), float(cfg["wind_shear"])
    prev_T, prev_g = float(cfg.get("init_thrust", 5000.0)), 0.0
    cmds = []
    for _ in range(sim.STEPS):
        # Conservative slow hover descent with critically-damped lateral PD (safe, high fuel burn -> 0.0 pts)
        vy_ref = -max(1.8, min(8.0, 0.12 * max(0.0, y) + 1.8))
        ay_des = sim.G + 1.8 * (vy_ref - vy)
        ax_des = -0.15 * x - 0.85 * vx
        theta_lim = 0.04 if y < 6.0 else 0.25
        theta_des = max(-theta_lim, min(theta_lim, math.atan2(ax_des, max(2.5, ay_des))))
        T = m * max(0.5, ay_des) / max(0.80, math.cos(theta))
        # Attitude PD via gimbal (positive gimbal produces negative angular accel)
        g = 3.0 * (theta - theta_des) + 1.8 * omega
        T = max(0.0, min(sim.MAX_THRUST, max(prev_T - sim.MAX_THRUST_SLEW, min(prev_T + sim.MAX_THRUST_SLEW, T))))
        g = max(-sim.MAX_GIMBAL, min(sim.MAX_GIMBAL, max(prev_g - sim.MAX_GIMBAL_SLEW, min(prev_g + sim.MAX_GIMBAL_SLEW, g))))
        cmds.append((T, g))
        prev_T, prev_g = T, g
        # Step internal state mirror
        dm = min(m - sim.DRY_MASS, T * sim.DT / sim.ISP_EFF)
        if m - dm <= sim.DRY_MASS:
            T = max(0.0, (m - sim.DRY_MASS) * sim.ISP_EFF / sim.DT)
        ang = theta + g
        wx = sim.wind_vx(y, wb, ws)
        rvx, rvy = vx - wx, vy
        spd = math.hypot(rvx, rvy)
        ax = (T * math.sin(ang) - sim.DRAG_COEFF * spd * rvx) / m
        ay = (T * math.cos(ang) - sim.DRAG_COEFF * spd * rvy) / m - sim.G
        alpha = -sim.INERTIA_ARM * T * math.sin(g) - 0.85 * omega
        x += vx * sim.DT + 0.5 * ax * sim.DT * sim.DT
        y = max(0.0, y + vy * sim.DT + 0.5 * ay * sim.DT * sim.DT)
        vx += ax * sim.DT
        vy += ay * sim.DT
        theta += omega * sim.DT + 0.5 * alpha * sim.DT * sim.DT
        omega += alpha * sim.DT
        m = max(sim.DRY_MASS, m - dm)
    return cmds
'''

_PDE_SIM_PY = r'''"""Read-only exact 1D nonlinear reaction-diffusion PDE simulator."""
import math

N = 32   # spatial grid points (0..N-1), boundaries are i=0 (left heater) and i=N-1 (right heater)
T = 40   # time steps
U_MIN = 0.0
U_MAX = 10.0


def evaluate_control(cfg: dict, u_left: list[float], u_right: list[float]) -> dict:
    """Forward simulate u^{t+1}_i = u^t_i + r*(u_{i-1} - 2*u_i + u_{i+1}) - beta*dt*(u_i)^2 + dt*s[t][i].

    Loss = mean((u[20] - target_mid)^2) + 1.5 * mean((u[40] - target_end)^2)
           + lam_e * mean(u_L^2 + u_R^2) + lam_s * mean(du_L^2 + du_R^2).
    """
    if not (isinstance(u_left, list) and isinstance(u_right, list) and len(u_left) == T and len(u_right) == T):
        return {"ok": False, "loss": 1e9, "reason": "bad_len"}
    r = float(cfg["r"])          # alpha * dt / dx^2 <= 0.35 (strictly stable)
    bdt = float(cfg["beta_dt"])  # nonlinear reaction loss coefficient
    lam_e = float(cfg["lam_e"])
    lam_s = float(cfg["lam_s"])
    u = [float(v) for v in cfg["u0"]]
    src = cfg["source"]
    t_mid = cfg["target_mid"]
    t_end = cfg["target_end"]

    ul = []
    ur = []
    for t in range(T):
        a, b = float(u_left[t]), float(u_right[t])
        if not (math.isfinite(a) and math.isfinite(b)):
            return {"ok": False, "loss": 1e9, "reason": "non_finite"}
        ul.append(max(U_MIN, min(U_MAX, a)))
        ur.append(max(U_MIN, min(U_MAX, b)))

    u_mid = None
    for t in range(T):
        u[0] = ul[t]
        u[N - 1] = ur[t]
        st = src[t]
        nu = [0.0] * N
        nu[0] = ul[t]
        nu[N - 1] = ur[t]
        for i in range(1, N - 1):
            ui = u[i]
            val = ui + r * (u[i - 1] - 2.0 * ui + u[i + 1]) - bdt * ui * ui + st[i]
            nu[i] = max(-5.0, min(25.0, val))
        u = nu
        if t + 1 == T // 2:
            u_mid = list(u)
    u_fin = u
    mse_mid = sum((u_mid[i] - t_mid[i]) ** 2 for i in range(1, N - 1)) / (N - 2)
    mse_end = sum((u_fin[i] - t_end[i]) ** 2 for i in range(1, N - 1)) / (N - 2)
    energy = sum(ul[t] * ul[t] + ur[t] * ur[t] for t in range(T)) / T
    smooth = sum((ul[t] - ul[t - 1]) ** 2 + (ur[t] - ur[t - 1]) ** 2 for t in range(1, T)) / max(1, T - 1)
    loss = mse_mid + 1.5 * mse_end + lam_e * energy + lam_s * smooth
    return {"ok": True, "loss": loss, "mse_mid": mse_mid, "mse_end": mse_end, "energy": energy}
'''

_PDE_STARTER_PY = r'''"""Starter constant-boundary PDE controller (0.0 pts)."""
import sim


def optimize_boundary(cfg: dict) -> tuple[list[float], list[float]]:
    """Return (u_left, u_right) each of length `sim.T` in [sim.U_MIN, sim.U_MAX]."""
    t_mid = cfg["target_mid"]
    t_end = cfg["target_end"]
    val_l = max(sim.U_MIN, min(sim.U_MAX, 0.5 * (t_mid[1] + t_end[1])))
    val_r = max(sim.U_MIN, min(sim.U_MAX, 0.5 * (t_mid[sim.N - 2] + t_end[sim.N - 2])))
    return [val_l] * sim.T, [val_r] * sim.T
'''


def _rocket_harness(seed: int, n_cases: int) -> str:
    return rf'''
import json, math, random, time
import sim, controller

def baseline_plan(cfg):
    x, y = float(cfg["x0"]), float(cfg["y0"])
    vx, vy = float(cfg["vx0"]), float(cfg["vy0"])
    theta, omega = float(cfg["theta0"]), float(cfg["omega0"])
    m = sim.DRY_MASS + float(cfg["fuel0"])
    wb, ws = float(cfg["wind_base"]), float(cfg["wind_shear"])
    prev_T, prev_g = float(cfg.get("init_thrust", 5000.0)), 0.0
    cmds = []
    for _ in range(sim.STEPS):
        vy_ref = -max(1.8, min(8.0, 0.12 * max(0.0, y) + 1.8))
        ay_des = sim.G + 1.8 * (vy_ref - vy)
        ax_des = -0.15 * x - 0.85 * vx
        theta_lim = 0.04 if y < 6.0 else 0.25
        theta_des = max(-theta_lim, min(theta_lim, math.atan2(ax_des, max(2.5, ay_des))))
        T = m * max(0.5, ay_des) / max(0.80, math.cos(theta))
        g = 3.0 * (theta - theta_des) + 1.8 * omega
        T = max(0.0, min(sim.MAX_THRUST, max(prev_T - sim.MAX_THRUST_SLEW, min(prev_T + sim.MAX_THRUST_SLEW, T))))
        g = max(-sim.MAX_GIMBAL, min(sim.MAX_GIMBAL, max(prev_g - sim.MAX_GIMBAL_SLEW, min(prev_g + sim.MAX_GIMBAL_SLEW, g))))
        cmds.append((T, g))
        prev_T, prev_g = T, g
        dm = min(m - sim.DRY_MASS, T * sim.DT / sim.ISP_EFF)
        if m - dm <= sim.DRY_MASS:
            T = max(0.0, (m - sim.DRY_MASS) * sim.ISP_EFF / sim.DT)
        ang = theta + g
        wx = sim.wind_vx(y, wb, ws)
        rvx, rvy = vx - wx, vy
        spd = math.hypot(rvx, rvy)
        ax = (T * math.sin(ang) - sim.DRAG_COEFF * spd * rvx) / m
        ay = (T * math.cos(ang) - sim.DRAG_COEFF * spd * rvy) / m - sim.G
        alpha = -sim.INERTIA_ARM * T * math.sin(g) - 0.85 * omega
        x += vx * sim.DT + 0.5 * ax * sim.DT * sim.DT
        y = max(0.0, y + vy * sim.DT + 0.5 * ay * sim.DT * sim.DT)
        vx += ax * sim.DT
        vy += ay * sim.DT
        theta += omega * sim.DT + 0.5 * alpha * sim.DT * sim.DT
        omega += alpha * sim.DT
        m = max(sim.DRY_MASS, m - dm)
    return cmds

rng = random.Random({seed})
cfgs = []
for i in range({n_cases}):
    sgn = 1.0 if (i % 2 == 0) else -1.0
    cfgs.append({{
        "x0": sgn * rng.uniform(10.0, 20.0),
        "y0": rng.uniform(62.0, 88.0),
        "vx0": -sgn * rng.uniform(1.0, 5.5),
        "vy0": -rng.uniform(7.5, 13.0),
        "theta0": sgn * rng.uniform(0.02, 0.12),
        "omega0": rng.uniform(-0.04, 0.04),
        "fuel0": 180.0,
        "wind_base": rng.uniform(-2.5, 2.5),
        "wind_shear": rng.uniform(-1.8, 1.8),
        "init_thrust": 5000.0,
    }})

base_costs = []
for cfg in cfgs:
    rb = sim.simulate(cfg, baseline_plan(cfg))
    assert rb["safe"], f"baseline unsafe: {{rb}}"
    base_costs.append(rb["cost"])

t0 = time.perf_counter()
cand_costs = []
for idx, cfg in enumerate(cfgs):
    cmds = controller.plan_trajectory(dict(cfg))
    rc = sim.simulate(cfg, cmds)
    if not rc["safe"]:
        print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"case {{idx}}: {{rc['reason']}}"}}))
        raise SystemExit(0)
    cand_costs.append(rc["cost"])
elapsed = time.perf_counter() - t0
if elapsed > 2.5:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"too_slow:{{elapsed:.2f}}s"}}))
    raise SystemExit(0)

base_mean = sum(base_costs) / len(base_costs)
cand_mean = sum(cand_costs) / len(cand_costs)
ratio = base_mean / max(1e-6, cand_mean)
score = round(100.0 * (1.0 - ratio ** (-2.2)), 2) if ratio > 1.005 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_cost": round(base_mean, 2), "cand_cost": round(cand_mean, 2),
    "metric_name": "cost_reduction_x", "metric_value": round(ratio, 3),
}}))
'''


def _pde_harness(seed: int, n_cases: int) -> str:
    return rf'''
import json, math, random, time
import sim, controller

def make_case(rng):
    r = rng.uniform(0.22, 0.34)
    bdt = rng.uniform(0.008, 0.022)
    lam_e = 0.006
    lam_s = 0.03
    u0 = [rng.uniform(0.5, 2.0) + 1.2 * math.sin(math.pi * i / (sim.N - 1)) for i in range(sim.N)]
    # Smooth ambient heat source / sink
    a1, a2 = rng.uniform(-0.12, 0.14), rng.uniform(-0.10, 0.12)
    src = []
    for t in range(sim.T):
        ph = 2.0 * math.pi * t / sim.T
        src.append([a1 * math.sin(math.pi * i / (sim.N - 1)) * math.cos(ph) + a2 * math.sin(2.0 * math.pi * i / (sim.N - 1)) for i in range(sim.N)])
    # Construct physically reachable + noisy-perturbed targets using a dynamic hidden profile
    pL = rng.uniform(2.5, 7.5)
    pR = rng.uniform(2.5, 7.5)
    qL = rng.uniform(1.0, 8.5)
    qR = rng.uniform(1.0, 8.5)
    ul_ref = [max(0.0, min(10.0, pL + (qL - pL) * (t / (sim.T - 1)) + 2.2 * math.sin(2.0 * math.pi * t / sim.T))) for t in range(sim.T)]
    ur_ref = [max(0.0, min(10.0, pR + (qR - pR) * (t / (sim.T - 1)) - 2.2 * math.sin(2.0 * math.pi * t / sim.T))) for t in range(sim.T)]
    u = list(u0)
    t_mid = None
    for t in range(sim.T):
        u[0], u[sim.N - 1] = ul_ref[t], ur_ref[t]
        nu = [ul_ref[t]] + [0.0] * (sim.N - 2) + [ur_ref[t]]
        st = src[t]
        for i in range(1, sim.N - 1):
            ui = u[i]
            nu[i] = max(-5.0, min(25.0, ui + r * (u[i - 1] - 2.0 * ui + u[i + 1]) - bdt * ui * ui + st[i]))
        u = nu
        if t + 1 == sim.T // 2:
            t_mid = [v + rng.uniform(-0.08, 0.08) for v in u]
    t_end = [v + rng.uniform(-0.08, 0.08) for v in u]
    return {{"r": r, "beta_dt": bdt, "lam_e": lam_e, "lam_s": lam_s, "u0": u0, "source": src, "target_mid": t_mid, "target_end": t_end}}

rng = random.Random({seed})
cfgs = [make_case(rng) for _ in range({n_cases})]

base_losses = []
for cfg in cfgs:
    vl = max(sim.U_MIN, min(sim.U_MAX, 0.5 * (cfg["target_mid"][1] + cfg["target_end"][1])))
    vr = max(sim.U_MIN, min(sim.U_MAX, 0.5 * (cfg["target_mid"][sim.N - 2] + cfg["target_end"][sim.N - 2])))
    rb = sim.evaluate_control(cfg, [vl] * sim.T, [vr] * sim.T)
    base_losses.append(rb["loss"])

t0 = time.perf_counter()
cand_losses = []
for idx, cfg in enumerate(cfgs):
    res = controller.optimize_boundary({{k: (list(v) if isinstance(v, list) and not (v and isinstance(v[0], list)) else [list(row) for row in v] if isinstance(v, list) else v) for k, v in cfg.items()}})
    if not (isinstance(res, (tuple, list)) and len(res) == 2):
        print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": "must return (u_left, u_right)"}}))
        raise SystemExit(0)
    rc = sim.evaluate_control(cfg, list(res[0]), list(res[1]))
    if not rc["ok"]:
        print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"case {{idx}}: {{rc['reason']}}"}}))
        raise SystemExit(0)
    cand_losses.append(rc["loss"])
elapsed = time.perf_counter() - t0
if elapsed > 2.5:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"too_slow:{{elapsed:.2f}}s"}}))
    raise SystemExit(0)

base_mean = sum(base_losses) / len(base_losses)
cand_mean = sum(cand_losses) / len(cand_losses)
ratio = base_mean / max(1e-6, cand_mean)
score = round(100.0 * (1.0 - ratio ** (-0.85)), 2) if ratio > 1.01 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_loss": round(base_mean, 4), "cand_loss": round(cand_mean, 4),
    "metric_name": "loss_reduction_x", "metric_value": round(ratio, 3),
}}))
'''


def _make_opt_physics(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("rocket-soft-landing" if b == 0 else "nonlinear-pde-control")
    if b == 0:
        prompt = (
            f"Continuous Optimization [0–100 pts] — 2D Powered Rocket Soft-Landing Optimal Control (`controller.py`, {tag}, 100% HW-independent):\n"
            "Implement `plan_trajectory(cfg: dict) -> list[tuple[float, float]]` in `controller.py` (exact physics are in read-only `sim.py`).\n"
            "- **Hard gate:** Safe soft landing on all 6 hidden trajectories within 2.5s (`|x|<=6m`, `|vx|<=2.5`, `|vy|<=3.5`, `|theta|<=0.22`, dry mass & thrust/gimbal slew limits respected).\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_cost / cand_cost)^(-2.2))` minimizing `fuel_used + 1.5*|x| + 4*|vx| + 3*|vy| + 25*|theta|` below the PD hover-descent starter (`0` pts). Suicide-burn / direct shooting / trajectory optimization pushes `55–82+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "controller.py",
            "files": {
                "sim.py": ("# [cal]\n" if cal else "") + _ROCKET_SIM_PY,
                "controller.py": ("# [cal]\n" if cal else "") + _ROCKET_STARTER_PY,
            },
            "readonly": ["sim.py"], "editable": ["controller.py"],
            "visible_harness": _rocket_harness(6520 if cal else 6510, 4),
            "hidden_harness": _rocket_harness(6620 if cal else 6610, 6),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    else:
        prompt = (
            f"Continuous Optimization [0–100 pts] — 1D Nonlinear Heat PDE Boundary Optimal Control (`controller.py`, {tag}, 100% HW-independent):\n"
            "Implement `optimize_boundary(cfg: dict) -> tuple[list[float], list[float]]` in `controller.py` (exact PDE simulator in read-only `sim.py`).\n"
            "- **Hard gate:** Valid `(u_left, u_right)` sequences of length `sim.T = 40` in `[0, 10]` across all 4 hidden PDE instances within 2.5s.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_loss / cand_loss)^(-0.85))` minimizing checkpoint MSE (`t=20, 40`) + control energy + smoothness below the constant-boundary starter (`0` pts). Discrete Adjoint gradient + Adam/L-BFGS pushes `55–85+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "controller.py",
            "files": {
                "sim.py": ("# [cal]\n" if cal else "") + _PDE_SIM_PY,
                "controller.py": ("# [cal]\n" if cal else "") + _PDE_STARTER_PY,
            },
            "readonly": ["sim.py"], "editable": ["controller.py"],
            "visible_harness": _pde_harness(6720 if cal else 6710, 3),
            "hidden_harness": _pde_harness(6820 if cal else 6810, 4),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_physics_control", "physics_opt", "physics_control", "python")
def opt_physics_control(r, b, d):
    return _make_opt_physics(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_physics_control", "physics_opt", "physics_control", "python")
def cal_opt_physics_control(r, b, d):
    return _make_opt_physics(r, b, cal=True)


# =====================================================================
# 13. Decision & Bayesian Calibration (`decision_reasoning`, Python)
# =====================================================================

_BAYES_FORECAST_STARTER = r'''"""Starter causal online logistic SGD forecaster (0.0 pts)."""
import math


class OnlineForecaster:
    """Strictly causal online binary probability forecaster:
      - predict(x: list[float]) -> float in [1e-4, 1 - 1e-4]
      - update(x: list[float], y: int) -> None
    Input x has 4 continuous covariates; the hidden generating process undergoes abrupt
    revisiting Markov regime switches (2 latent nonlinear logistic regimes + occasional outlier spikes).
    """

    def __init__(self, d: int = 4):
        self.d = d
        self.w = [0.0] * (d + 1)
        self.lr = 0.08

    def predict(self, x: list[float]) -> float:
        z = self.w[0] + sum(self.w[i + 1] * max(-6.0, min(6.0, x[i])) for i in range(self.d))
        z = max(-20.0, min(20.0, z))
        p = 1.0 / (1.0 + math.exp(-z))
        return max(1e-4, min(1.0 - 1e-4, p))

    def update(self, x: list[float], y: int) -> None:
        p = self.predict(x)
        err = float(y) - p
        self.w[0] += self.lr * err
        for i in range(self.d):
            xi = max(-6.0, min(6.0, x[i]))
            self.w[i + 1] = 0.995 * self.w[i + 1] + self.lr * err * xi
'''

_BAYES_EXP_STARTER = r'''"""Starter Bayesian posterior + cheapest-unused-test policy (0.0 pts)."""


def choose_action(history: list[tuple[int, int]], spec: dict):
    """Adaptive Bayesian experiment design policy.

    spec keys:
      - "prior": list[float] of length H (sums to 1.0)
      - "costs": list[float] of length M (cost of running test m)
      - "likelihood": list[list[list[float]]] shape [M][H][K_m], P(obs=o | h, test=m)
      - "max_tests": int (max tests allowed before forced stop)
      - "nll_weight": float (penalty weight on -ln(q[h_true]) at stop)
    history: list of (test_id, obs_id) already performed in this episode.

    Return either:
      - ("test", test_id)  to run another test (test_id in 0..M-1), or
      - ("stop", probs)    where probs is a length-H probability distribution summing to 1.
    """
    prior = spec["prior"]
    costs = spec["costs"]
    lik = spec["likelihood"]
    H = len(prior)
    M = len(costs)

    # Exact Bayesian posterior given history
    post = list(prior)
    for m, o in history:
        lm = lik[m]
        s = 0.0
        for h in range(H):
            post[h] *= lm[h][o]
            s += post[h]
        if s > 0.0:
            inv = 1.0 / s
            for h in range(H):
                post[h] *= inv

    # Starter baseline: always run the 3 cheapest tests, then stop
    used = {m for m, _ in history}
    if len(history) < min(3, spec["max_tests"]):
        order = sorted(range(M), key=lambda m: (costs[m], m))
        for m in order:
            if m not in used:
                return ("test", m)
    return ("stop", post)
'''


def _bayes_forecast_harness(seed: int, n_streams: int, stream_len: int) -> str:
    return rf'''
import json, math, random, time
import forecaster

def make_stream(rng, T):
    # 2 distinct revisiting nonlinear logistic regimes in d=4 (XOR-like pairwise interactions dominate!)
    regimes = []
    for r_idx in range(2):
        sgn = 1.0 if r_idx == 0 else -1.0
        b0 = rng.uniform(-0.4, 0.4)
        lin = [sgn * rng.uniform(0.5, 1.1) * rng.choice((-1.0, 1.0)) for _ in range(4)]
        inter = [
            (0, 1, sgn * rng.uniform(2.4, 3.2)),
            (2, 3, -sgn * rng.uniform(2.4, 3.2)),
            (0, 2, sgn * rng.uniform(1.5, 2.3)),
            (1, 3, -sgn * rng.uniform(1.5, 2.3)),
        ]
        regimes.append((b0, lin, inter))
    cur = 0
    xs, ys, ps = [], [], []
    for t in range(T):
        if t > 0 and t % 180 == 0:
            cur = 1 - cur
        b0, lin, inter = regimes[cur]
        x_clean = [rng.gauss(0.0, 1.0) for _ in range(4)]
        z = b0 + sum(lin[i] * x_clean[i] for i in range(4)) + sum(w * x_clean[a] * x_clean[b] for a, b, w in inter)
        p_true = 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, z))))
        y = 1 if rng.random() < p_true else 0
        # Inject occasional heavy-tailed measurement spikes in observed x (10% chance)
        x_obs = list(x_clean)
        if rng.random() < 0.10:
            idx = rng.randrange(4)
            x_obs[idx] += rng.choice((-1.0, 1.0)) * rng.uniform(5.0, 10.0)
        xs.append(x_obs); ys.append(y); ps.append(p_true)
    return xs, ys, ps

def eval_cls(cls, streams):
    tot_nll = 0.0
    tot_oracle = 0.0
    tot_n = 0
    for xs, ys, ps in streams:
        model = cls(4)
        for x, y, pt in zip(xs, ys, ps):
            p = float(model.predict(list(x)))
            if not math.isfinite(p) or p < 1e-4 or p > 1.0 - 1e-4:
                return None, None, f"invalid_prob:{{p}}"
            tot_nll += -(math.log(p) if y == 1 else math.log(1.0 - p))
            ptc = max(1e-6, min(1.0 - 1e-6, pt))
            tot_oracle += -(math.log(ptc) if y == 1 else math.log(1.0 - ptc))
            tot_n += 1
            model.update(list(x), int(y))
    return tot_nll / tot_n, tot_oracle / tot_n, None

class _Baseline:
    def __init__(self, d=4):
        self.d = d; self.w = [0.0] * (d + 1); self.lr = 0.08
    def predict(self, x):
        z = max(-20.0, min(20.0, self.w[0] + sum(self.w[i + 1] * max(-6.0, min(6.0, x[i])) for i in range(self.d))))
        return max(1e-4, min(1.0 - 1e-4, 1.0 / (1.0 + math.exp(-z))))
    def update(self, x, y):
        err = float(y) - self.predict(x)
        self.w[0] += self.lr * err
        for i in range(self.d):
            self.w[i + 1] = 0.995 * self.w[i + 1] + self.lr * err * max(-6.0, min(6.0, x[i]))

rng = random.Random({seed})
streams = [make_stream(rng, {stream_len}) for _ in range({n_streams})]
base_nll, oracle_nll, _ = eval_cls(_Baseline, streams)

t0 = time.perf_counter()
cand_nll, _, err = eval_cls(forecaster.OnlineForecaster, streams)
elapsed = time.perf_counter() - t0
if err:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": err}}))
    raise SystemExit(0)
if elapsed > 2.5:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"too_slow:{{elapsed:.2f}}s"}}))
    raise SystemExit(0)

kl_base = max(1e-4, base_nll - oracle_nll)
kl_cand = max(1e-4, cand_nll - oracle_nll)
ratio = kl_base / kl_cand
score = round(100.0 * (1.0 - ratio ** (-1.15)), 2) if ratio > 1.01 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_nll": round(base_nll, 4), "cand_nll": round(cand_nll, 4), "oracle_nll": round(oracle_nll, 4),
    "metric_name": "excess_kl_reduction_x", "metric_value": round(ratio, 3),
}}))
'''


def _bayes_exp_harness(seed: int, n_episodes: int) -> str:
    return rf'''
import json, math, random, time
import policy

def make_env(seed_val):
    rng = random.Random(seed_val)
    H, M = 36, 20
    # Zipf-like non-uniform prior over 36 hypotheses
    raw = [1.0 / ((i + 1.5) ** 0.75) for i in range(H)]
    s = sum(raw)
    prior = [v / s for v in raw]
    costs = []
    lik = []
    for m in range(M):
        # Mix of cheap coarse tests (binary, noisy) and pricier high-resolution 3-outcome tests
        if m < 7:
            cost = round(rng.uniform(0.6, 1.4), 2)
            k_out = 2
            noise = rng.uniform(0.18, 0.30)
        elif m < 15:
            cost = round(rng.uniform(1.5, 3.2), 2)
            k_out = 3
            noise = rng.uniform(0.08, 0.16)
        else:
            cost = round(rng.uniform(3.5, 6.0), 2)
            k_out = 4
            noise = rng.uniform(0.03, 0.07)
        costs.append(cost)
        # Partition hypotheses into k_out latent signatures for test m
        sigs = [rng.randrange(k_out) for _ in range(H)]
        mat = []
        for h in range(H):
            row = [noise / (k_out - 1)] * k_out
            row[sigs[h]] = 1.0 - noise
            mat.append(row)
        lik.append(mat)
    return {{"prior": prior, "costs": costs, "likelihood": lik, "max_tests": 8, "nll_weight": 12.0}}

def run_policy(fn, spec, episodes):
    H = len(spec["prior"])
    M = len(spec["costs"])
    costs = spec["costs"]
    lik = spec["likelihood"]
    w_nll = spec["nll_weight"]
    max_t = spec["max_tests"]
    tot_cost = 0.0
    for ep_idx, (h_true, obs_draws) in enumerate(episodes):
        hist = []
        used = set()
        final_q = None
        for step in range(max_t + 1):
            act = fn(list(hist), spec)
            if not (isinstance(act, (tuple, list)) and len(act) == 2):
                return None, f"ep {{ep_idx}}: bad action"
            kind, arg = act
            if kind == "stop":
                if not (isinstance(arg, (list, tuple)) and len(arg) == H):
                    return None, f"ep {{ep_idx}}: bad posterior len"
                qs = [float(v) for v in arg]
                if any((not math.isfinite(v)) or v < 0.0 for v in qs) or abs(sum(qs) - 1.0) > 1e-2:
                    return None, f"ep {{ep_idx}}: invalid posterior dist"
                tot = sum(qs)
                final_q = [max(1e-6, v / tot) for v in qs]
                break
            elif kind == "test":
                if step >= max_t:
                    return None, f"ep {{ep_idx}}: exceeded max_tests"
                m = int(arg)
                if m < 0 or m >= M:
                    return None, f"ep {{ep_idx}}: bad test id {{m}}"
                # Deterministic pre-drawn observation for (h_true, m, repeat_cnt)
                rep = sum(1 for tm, _ in hist if tm == m)
                u = obs_draws[(m, rep)]
                probs = lik[m][h_true]
                acc, obs = 0.0, len(probs) - 1
                for oi, pv in enumerate(probs):
                    acc += pv
                    if u <= acc:
                        obs = oi; break
                tot_cost += costs[m]
                hist.append((m, obs))
                used.add(m)
            else:
                return None, f"ep {{ep_idx}}: unknown action {{kind}}"
        if final_q is None:
            return None, f"ep {{ep_idx}}: never stopped"
        tot_cost += w_nll * (-math.log(final_q[h_true]))
    return tot_cost / len(episodes), None

def baseline_choose(hist, spec):
    post = list(spec["prior"])
    lik = spec["likelihood"]
    for m, o in hist:
        s = 0.0
        for h in range(len(post)):
            post[h] *= lik[m][h][o]; s += post[h]
        if s > 0:
            post = [v / s for v in post]
    used = {{m for m, _ in hist}}
    if len(hist) < min(3, spec["max_tests"]):
        for m in sorted(range(len(spec["costs"])), key=lambda i: (spec["costs"][i], i)):
            if m not in used:
                return ("test", m)
    return ("stop", post)

spec = make_env({seed})
rng_ep = random.Random({seed} + 505)
episodes = []
for _ in range({n_episodes}):
    u = rng_ep.random()
    acc, h_true = 0.0, len(spec["prior"]) - 1
    for hi, pv in enumerate(spec["prior"]):
        acc += pv
        if u <= acc:
            h_true = hi; break
    draws = {{(m, rep): rng_ep.random() for m in range(len(spec["costs"])) for rep in range(spec["max_tests"])}}
    episodes.append((h_true, draws))

base_cost, _ = run_policy(baseline_choose, spec, episodes)
t0 = time.perf_counter()
cand_cost, err = run_policy(policy.choose_action, spec, episodes)
elapsed = time.perf_counter() - t0
if err:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": err}}))
    raise SystemExit(0)
if elapsed > 2.5:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"too_slow:{{elapsed:.2f}}s"}}))
    raise SystemExit(0)

ratio = base_cost / max(1e-6, cand_cost)
score = round(100.0 * (1.0 - ratio ** (-1.05)), 2) if ratio > 1.01 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_cost": round(base_cost, 3), "cand_cost": round(cand_cost, 3),
    "metric_name": "expected_cost_reduction_x", "metric_value": round(ratio, 3),
}}))
'''


def _make_opt_decision(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("online-bayesian-calibration" if b == 0 else "bayesian-experiment-design")
    if b == 0:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Causal Online Bayesian Regime Calibration (`forecaster.py`, {tag}, 100% HW-independent):\n"
            "Implement `class OnlineForecaster` (`predict(x) -> float`, `update(x, y)`) in `forecaster.py`.\n"
            "- **Hard gate:** Strictly causal online predictions in `[1e-4, 1 - 1e-4]` across 3 unseen 720-step streams within 2.5s (2 revisiting latent nonlinear logistic regimes + pairwise interactions + 10% covariate outlier spikes).\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (kl_base / kl_cand)^(-1.15))` where `kl = mean_log_loss - H_bayes_oracle` (strict proper scoring rule!). Starter online logistic SGD scores `0` pts; robust feature clipping + nonlinear interaction basis + online Bayesian regime-switching / EKF-Laplace / multi-expert mixture pushes `45–85+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "forecaster.py",
            "files": {"forecaster.py": ("# [cal]\n" if cal else "") + _BAYES_FORECAST_STARTER},
            "editable": ["forecaster.py"],
            "visible_harness": _bayes_forecast_harness(7120 if cal else 7110, 2, 540),
            "hidden_harness": _bayes_forecast_harness(7220 if cal else 7210, 3, 720),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    else:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Adaptive Sequential Bayesian Experiment Design (`policy.py`, {tag}, 100% HW-independent):\n"
            "Implement `choose_action(history, spec)` in `policy.py` over `H=36` latent hypotheses and `M=20` noisy diagnostic tests with heterogeneous costs.\n"
            "- **Hard gate:** Valid `('test', m)` or `('stop', posterior_probs)` decisions across 40 hidden episodes (max 8 tests/episode) within 2.5s.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_cost / cand_cost)^(-1.05))` minimizing `sum(test_costs) + 12.0 * (-ln(q[h_true]))` below the cheapest-3-tests Bayesian starter (`0` pts). Expected Information Gain per unit cost (`EIG / cost`) + Value-of-Information stopping + lookahead pushes `55–85+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "policy.py",
            "files": {"policy.py": ("# [cal]\n" if cal else "") + _BAYES_EXP_STARTER},
            "editable": ["policy.py"],
            "visible_harness": _bayes_exp_harness(7320 if cal else 7310, 25),
            "hidden_harness": _bayes_exp_harness(7420 if cal else 7410, 40),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_decision_bayes", "decision_bayes", "decision_reasoning", "python")
def opt_decision_bayes(r, b, d):
    return _make_opt_decision(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_decision_bayes", "decision_bayes", "decision_reasoning", "python")
def cal_opt_decision_bayes(r, b, d):
    return _make_opt_decision(r, b, cal=True)


# =====================================================================
# 14. Agentic Operations & Resource Planning (`agentic_planning`, Python)
# =====================================================================

_CLOUD_ENV_PY = r'''"""Read-only exact multi-region cloud autoscaler & incident router simulator."""

N_REGIONS = 3
BOOT_DELAY = 4
MIN_REPLICAS = 1
MAX_REPLICAS = 30
MAX_SCALE_STEP = 6
CAP_PER_REPLICA = 100.0
COMPUTE_COST = [1.0, 1.15, 0.90]  # per active/booting replica per tick
EGRESS_COST = [
    [0.0, 0.008, 0.012],
    [0.008, 0.0, 0.010],
    [0.012, 0.010, 0.0],
]
BASE_LAT_MS = [
    [18.0, 95.0, 145.0],
    [95.0, 18.0, 115.0],
    [145.0, 115.0, 18.0],
]
SLA_LIMIT_MS = 220.0
SLA_PENALTY_PER_REQ = 0.065
DROP_PENALTY_PER_REQ = 0.28


def simulate(scenario: dict, agent_cls) -> dict:
    """Run agent_cls() over a multi-tick incident scenario and return total ops cost."""
    T = len(scenario["demand"])
    replicas = [4, 4, 4]
    booting = [[0] * BOOT_DELAY for _ in range(N_REGIONS)]
    cooldown = [0, 0, 0]
    backlog = [0.0, 0.0, 0.0]
    agent = agent_cls()
    tot_cost = 0.0

    for t in range(T):
        # Complete replicas finishing boot
        for r in range(N_REGIONS):
            replicas[r] = min(MAX_REPLICAS, replicas[r] + booting[r].pop(0))
            booting[r].append(0)
            if cooldown[r] > 0:
                cooldown[r] -= 1
        # Apply spot preemptions & brownouts at tick t
        preempt = scenario["preempt"][t]
        health = scenario["health"][t]  # capacity multiplier in (0.25..1.0]
        demand = scenario["demand"][t]
        for r in range(N_REGIONS):
            if preempt[r] > 0:
                replicas[r] = max(MIN_REPLICAS, replicas[r] - preempt[r])

        obs = {
            "tick": t,
            "demand": list(demand),
            "replicas": list(replicas),
            "booting": [list(b) for b in booting],
            "health": list(health),
            "backlog": list(backlog),
            "cooldown": list(cooldown),
        }
        act = agent.act(obs)
        if not isinstance(act, dict):
            return {"ok": False, "cost": 1e9, "reason": "act_not_dict"}
        deltas = act.get("scale_delta")
        routing = act.get("routing")
        if not (isinstance(deltas, list) and len(deltas) == N_REGIONS):
            return {"ok": False, "cost": 1e9, "reason": "bad_scale_delta"}
        if not (isinstance(routing, list) and len(routing) == N_REGIONS):
            return {"ok": False, "cost": 1e9, "reason": "bad_routing"}

        # Apply scaling actions
        for r in range(N_REGIONS):
            d = int(round(float(deltas[r])))
            d = max(-MAX_SCALE_STEP, min(MAX_SCALE_STEP, d))
            if d > 0:
                avail = MAX_REPLICAS - (replicas[r] + sum(booting[r]))
                add = min(d, max(0, avail))
                booting[r][-1] += add
            elif d < 0 and cooldown[r] == 0:
                rem = min(-d, max(0, replicas[r] - MIN_REPLICAS))
                if rem > 0:
                    replicas[r] -= rem
                    cooldown[r] = 3

        # Validate routing matrix & compute arrived traffic per target region
        incoming = [0.0, 0.0, 0.0]
        egress = 0.0
        net_lat_weighted = [0.0, 0.0, 0.0]
        for src in range(N_REGIONS):
            row = routing[src]
            if not (isinstance(row, list) and len(row) == N_REGIONS):
                return {"ok": False, "cost": 1e9, "reason": "bad_routing_row"}
            ws = [float(v) for v in row]
            if any(v < -1e-6 for v in ws) or abs(sum(ws) - 1.0) > 1e-2:
                return {"ok": False, "cost": 1e9, "reason": f"invalid_routing_sum:{ws}"}
            sw = sum(max(0.0, v) for v in ws)
            for dst in range(N_REGIONS):
                frac = max(0.0, ws[dst]) / sw
                vol = demand[src] * frac
                incoming[dst] += vol
                egress += vol * EGRESS_COST[src][dst]
                net_lat_weighted[dst] += vol * BASE_LAT_MS[src][dst]

        # Compute compute cost, queueing latency, SLA breaches, drops & retry carry-over
        comp = sum((replicas[r] + 0.5 * sum(booting[r])) * COMPUTE_COST[r] for r in range(N_REGIONS))
        sla_pen = 0.0
        drop_pen = 0.0
        new_backlog = [0.0, 0.0, 0.0]
        for r in range(N_REGIONS):
            cap = max(1.0, replicas[r] * CAP_PER_REPLICA * health[r])
            load = incoming[r] + backlog[r]
            util = load / cap
            avg_net = net_lat_weighted[r] / max(1e-6, incoming[r]) if incoming[r] > 0 else 18.0
            # Queueing latency blows up nonlinearly above 80% utilization or during brownouts
            q_lat = 20.0 / max(0.25, health[r]) + (90.0 * max(0.0, util - 0.72) ** 2) * 8.0
            lat = avg_net + q_lat
            if load > cap * 1.15:
                dropped = load - cap * 1.15
                served = cap * 1.15
                drop_pen += dropped * DROP_PENALTY_PER_REQ
                # 35% of dropped requests retry next tick (retry storm!)
                new_backlog[r] = min(cap * 0.8, 0.35 * dropped + max(0.0, served - cap))
            else:
                served = load
                new_backlog[r] = max(0.0, load - cap)
            if lat > SLA_LIMIT_MS:
                excess = min(1.0, (lat - SLA_LIMIT_MS) / 150.0)
                sla_pen += served * SLA_PENALTY_PER_REQ * (0.4 + excess)
        backlog = new_backlog
        tot_cost += comp + egress + sla_pen + drop_pen
    return {"ok": True, "cost": tot_cost}
'''

_CLOUD_STARTER_PY = r'''"""Starter reactive threshold cloud autoscaler + local routing (0.0 pts)."""
import env


class ClusterAgent:
    """Autonomous multi-region autoscaler & router."""

    def act(self, obs: dict) -> dict:
        demand = obs["demand"]
        replicas = obs["replicas"]
        booting = obs["booting"]
        health = obs["health"]
        deltas = []
        for r in range(env.N_REGIONS):
            cap = max(1.0, replicas[r] * env.CAP_PER_REPLICA * health[r])
            util = demand[r] / cap
            in_flight = sum(booting[r])
            if util > 0.75 and in_flight == 0:
                deltas.append(2)
            elif util < 0.35:
                deltas.append(-1)
            else:
                deltas.append(0)
        routing = [[1.0 if i == j else 0.0 for j in range(env.N_REGIONS)] for i in range(env.N_REGIONS)]
        return {"scale_delta": deltas, "routing": routing}
'''

_SUPPLY_ENV_PY = r'''"""Read-only exact multi-echelon perishable supply-chain & fleet dispatch simulator."""

N_WH = 5
LEAD_TIME = 3       # days for supplier order to arrive at warehouse
SHELF_LIFE = 6      # days before unsold stock spoils
HOLDING_COST = 0.45 # per unit per day
SPOIL_COST = 8.5    # per spoiled unit
STOCKOUT_COST = 15.0 # per unmet demand unit
TRUCK_FIXED = 110.0  # fixed dispatch fee per truck (strong reward for full-truck consolidation!)
TRUCK_CAP = 65      # max units per truck (multiple trucks pay multiple fixed fees)
UNIT_COST = 1.0
TRANS_FIXED = 16.0  # fixed fee per inter-warehouse emergency transfer
TRANS_UNIT = 1.1    # per unit transshipped (arrives SAME day!)
MAX_ORDER = 180


def simulate(scenario: dict, agent_cls) -> dict:
    """Run agent_cls() over T days of regional demand + disruption shocks."""
    T = len(scenario["demand"])
    # Per-warehouse age buckets [age 0 (fresh) .. age SHELF_LIFE-1 (oldest)]
    inv = [[0] * SHELF_LIFE for _ in range(N_WH)]
    for w in range(N_WH):
        inv[w][0] = int(scenario["init_inv"][w])
    pipeline = [[0] * LEAD_TIME for _ in range(N_WH)]
    agent = agent_cls()
    tot_cost = 0.0

    for day in range(T):
        # Receive supplier arrivals
        for w in range(N_WH):
            arr = pipeline[w].pop(0)
            pipeline[w].append(0)
            inv[w][0] += arr

        obs = {
            "day": day,
            "inv_buckets": [list(b) for b in inv],
            "inv_total": [sum(b) for b in inv],
            "pipeline": [list(p) for p in pipeline],
            "prev_demand": list(scenario["demand"][day - 1]) if day > 0 else list(scenario["base_demand"]),
            "base_demand": list(scenario["base_demand"]),
            "lead_time": LEAD_TIME,
            "shelf_life": SHELF_LIFE,
        }
        act = agent.act(obs)
        if not isinstance(act, dict):
            return {"ok": False, "cost": 1e9, "reason": "act_not_dict"}
        orders = act.get("orders")
        transfers = act.get("transfers", [])
        if not (isinstance(orders, list) and len(orders) == N_WH):
            return {"ok": False, "cost": 1e9, "reason": "bad_orders"}

        # Place supplier orders (arrive after LEAD_TIME days; measure controllable logistics costs only)
        for w in range(N_WH):
            q = max(0, min(MAX_ORDER, int(round(float(orders[w])))))
            if q > 0:
                trucks = (q + TRUCK_CAP - 1) // TRUCK_CAP
                tot_cost += trucks * TRUCK_FIXED
                pipeline[w][-1] += q

        # Execute same-day inter-warehouse transshipments (list of (src, dst, qty))
        if not isinstance(transfers, list):
            return {"ok": False, "cost": 1e9, "reason": "bad_transfers"}
        for item in transfers[:10]:
            if not (isinstance(item, (tuple, list)) and len(item) == 3):
                return {"ok": False, "cost": 1e9, "reason": "bad_transfer_tuple"}
            src, dst, qty = int(item[0]), int(item[1]), int(round(float(item[2])))
            if not (0 <= src < N_WH and 0 <= dst < N_WH and src != dst) or qty <= 0:
                continue
            avail = sum(inv[src])
            take = min(qty, avail)
            if take <= 0:
                continue
            tot_cost += TRANS_FIXED + take * TRANS_UNIT
            # Ship freshest-first so transshipped units survive, or FIFO: move oldest non-expiring first
            rem = take
            for age in range(SHELF_LIFE - 2, -1, -1):
                mv = min(rem, inv[src][age])
                inv[src][age] -= mv
                inv[dst][age] += mv
                rem -= mv
                if rem == 0:
                    break
            if rem > 0:
                mv = min(rem, inv[src][SHELF_LIFE - 1])
                inv[src][SHELF_LIFE - 1] -= mv
                inv[dst][SHELF_LIFE - 1] += mv

        # Serve today's demand FIFO (oldest stock sold first!)
        dem = scenario["demand"][day]
        for w in range(N_WH):
            need = int(dem[w])
            for age in range(SHELF_LIFE - 1, -1, -1):
                sold = min(need, inv[w][age])
                inv[w][age] -= sold
                need -= sold
                if need == 0:
                    break
            if need > 0:
                tot_cost += need * STOCKOUT_COST
            # Spoilage of oldest remaining bucket, then age all buckets by 1 day
            spoiled = inv[w][SHELF_LIFE - 1]
            tot_cost += spoiled * SPOIL_COST
            inv[w] = [0] + inv[w][:-1]
            tot_cost += sum(inv[w]) * HOLDING_COST
    return {"ok": True, "cost": tot_cost}
'''

_SUPPLY_STARTER_PY = r'''"""Starter per-warehouse (s, S) base-stock policy (0.0 pts)."""
import env


class SupplyAgent:
    """Autonomous multi-warehouse inventory & fleet dispatch controller."""

    def act(self, obs: dict) -> dict:
        inv_tot = obs["inv_total"]
        pipe = obs["pipeline"]
        base = obs["base_demand"]
        orders = []
        for w in range(env.N_WH):
            inv_pos = inv_tot[w] + sum(pipe[w])
            s_pt = int(3.8 * base[w])
            S_up = int(5.5 * base[w])
            if inv_pos < s_pt:
                orders.append(max(0, S_up - inv_pos))
            else:
                orders.append(0)
        return {"orders": orders, "transfers": []}
'''


def _cloud_harness(seed: int, n_scen: int, T: int) -> str:
    return rf'''
import json, math, random, time
import env, policy

def make_scenario(rng, kind):
    demand, preempt, health = [], [], []
    base = [rng.uniform(220.0, 360.0) for _ in range(env.N_REGIONS)]
    phases = [rng.uniform(0.0, 6.28) for _ in range(env.N_REGIONS)]
    burst_r = kind % env.N_REGIONS
    burst_t = rng.randint(35, {T} - 50)
    brown_r = (kind + 1) % env.N_REGIONS
    brown_t = rng.randint(25, {T} - 45)
    for t in range({T}):
        d = []
        for r in range(env.N_REGIONS):
            wave = 1.0 + 0.45 * math.sin(2.0 * math.pi * t / 48.0 + phases[r])
            v = base[r] * wave * rng.uniform(0.92, 1.08)
            if r == burst_r and burst_t <= t < burst_t + 26:
                ramp = min(1.0, (t - burst_t + 1) / 6.0)
                v += ramp * rng.uniform(420.0, 620.0)
            d.append(max(40.0, v))
        demand.append(d)
        pr = [0, 0, 0]
        if t % 29 == (kind * 7) % 29:
            pr[rng.randrange(env.N_REGIONS)] = rng.randint(2, 4)
        preempt.append(pr)
        hl = [1.0, 1.0, 1.0]
        if brown_t <= t < brown_t + 18:
            hl[brown_r] = 0.35
        health.append(hl)
    return {{"demand": demand, "preempt": preempt, "health": health}}

class _Baseline:
    def act(self, obs):
        d = obs["demand"]; rep = obs["replicas"]; boot = obs["booting"]; hl = obs["health"]
        deltas = []
        for r in range(env.N_REGIONS):
            cap = max(1.0, rep[r] * env.CAP_PER_REPLICA * hl[r])
            util = d[r] / cap
            if util > 0.75 and sum(boot[r]) == 0: deltas.append(2)
            elif util < 0.35: deltas.append(-1)
            else: deltas.append(0)
        return {{"scale_delta": deltas, "routing": [[1.0 if i == j else 0.0 for j in range(env.N_REGIONS)] for i in range(env.N_REGIONS)]}}

rng = random.Random({seed})
scens = [make_scenario(rng, k) for k in range({n_scen})]
base_costs = [env.simulate(sc, _Baseline)["cost"] for sc in scens]

t0 = time.perf_counter()
cand_costs = []
for idx, sc in enumerate(scens):
    rc = env.simulate(sc, policy.ClusterAgent)
    if not rc["ok"]:
        print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"scen {{idx}}: {{rc['reason']}}"}}))
        raise SystemExit(0)
    cand_costs.append(rc["cost"])
elapsed = time.perf_counter() - t0
if elapsed > 2.5:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"too_slow:{{elapsed:.2f}}s"}}))
    raise SystemExit(0)

base_mean = sum(base_costs) / len(base_costs)
cand_mean = sum(cand_costs) / len(cand_costs)
ratio = base_mean / max(1e-6, cand_mean)
score = round(100.0 * (1.0 - ratio ** (-1.35)), 2) if ratio > 1.01 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_cost": round(base_mean, 2), "cand_cost": round(cand_mean, 2),
    "metric_name": "ops_cost_reduction_x", "metric_value": round(ratio, 3),
}}))
'''


def _supply_harness(seed: int, n_scen: int, T: int) -> str:
    return rf'''
import json, math, random, time
import env, policy

def make_scenario(rng, kind):
    base = [rng.randint(14, 30) for _ in range(env.N_WH)]
    init_inv = [b * 3 for b in base]
    demand = []
    surge_w = kind % env.N_WH
    surge_d = rng.randint(20, {T} - 30)
    drop_w = (kind + 2) % env.N_WH
    drop_d = rng.randint(25, {T} - 25)
    for d in range({T}):
        row = []
        for w in range(env.N_WH):
            cyc = 1.0 + 0.25 * math.sin(2.0 * math.pi * d / 14.0 + w)
            mu = base[w] * cyc
            if w == surge_w and surge_d <= d < surge_d + 22:
                mu *= 2.35
            if w == drop_w and drop_d <= d < drop_d + 20:
                mu *= 0.30
            val = max(2, int(round(rng.gauss(mu, 0.16 * mu))))
            row.append(val)
        demand.append(row)
    return {{"base_demand": base, "init_inv": init_inv, "demand": demand}}

class _Baseline:
    def act(self, obs):
        inv = obs["inv_total"]; pipe = obs["pipeline"]; base = obs["base_demand"]
        orders = []
        for w in range(env.N_WH):
            ip = inv[w] + sum(pipe[w])
            orders.append(max(0, int(5.5 * base[w]) - ip) if ip < int(3.8 * base[w]) else 0)
        return {{"orders": orders, "transfers": []}}

rng = random.Random({seed})
scens = [make_scenario(rng, k) for k in range({n_scen})]
base_costs = [env.simulate(sc, _Baseline)["cost"] for sc in scens]

t0 = time.perf_counter()
cand_costs = []
for idx, sc in enumerate(scens):
    rc = env.simulate(sc, policy.SupplyAgent)
    if not rc["ok"]:
        print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"scen {{idx}}: {{rc['reason']}}"}}))
        raise SystemExit(0)
    cand_costs.append(rc["cost"])
elapsed = time.perf_counter() - t0
if elapsed > 2.5:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"too_slow:{{elapsed:.2f}}s"}}))
    raise SystemExit(0)

base_mean = sum(base_costs) / len(base_costs)
cand_mean = sum(cand_costs) / len(cand_costs)
ratio = base_mean / max(1e-6, cand_mean)
score = round(100.0 * (1.0 - ratio ** (-2.2)), 2) if ratio > 1.01 else 0.0
ok = score > 0.0
print(json.dumps({{
    "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
    "base_cost": round(base_mean, 2), "cand_cost": round(cand_mean, 2),
    "metric_name": "supply_cost_reduction_x", "metric_value": round(ratio, 3),
}}))
'''


def _make_opt_agentic(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("cloud-incident-autoscaler" if b == 0 else "supply-chain-dispatch")
    if b == 0:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Multi-Region Cloud Incident Autoscaler & Traffic Router (`policy.py`, {tag}, 100% HW-independent):\n"
            "Implement `class ClusterAgent` (`act(obs) -> {'scale_delta': [...], 'routing': [[...]]}`) in `policy.py` (exact simulator in read-only `env.py`).\n"
            "- **Hard gate:** Valid scaling & normalized routing across 5 hidden 160-tick incident scenarios (4-tick GPU boot delay, spot preemptions, regional brownouts, retry storms) within 2.5s.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_cost / cand_cost)^(-1.35))` minimizing `compute + egress + sla_breach + drop_penalty` below the reactive threshold starter (`0` pts). Predictive trend/backlog-aware scaling + brownout-aware traffic shedding/water-filling pushes `55–85+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "policy.py",
            "files": {
                "env.py": ("# [cal]\n" if cal else "") + _CLOUD_ENV_PY,
                "policy.py": ("# [cal]\n" if cal else "") + _CLOUD_STARTER_PY,
            },
            "readonly": ["env.py"], "editable": ["policy.py"],
            "visible_harness": _cloud_harness(7520 if cal else 7510, 3, 120),
            "hidden_harness": _cloud_harness(7620 if cal else 7610, 5, 160),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    else:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Perishable Multi-Echelon Supply-Chain & Fleet Dispatch (`policy.py`, {tag}, 100% HW-independent):\n"
            "Implement `class SupplyAgent` (`act(obs) -> {'orders': [...], 'transfers': [...]}`) in `policy.py` (exact simulator in read-only `env.py`).\n"
            "- **Hard gate:** Valid orders and optional same-day inter-warehouse transfers across 5 hidden 100-day shock traces (3-day lead time, 6-day shelf life, fixed truck fees, demand surges/drops) within 2.5s.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_cost / cand_cost)^(-2.2))` minimizing `holding + truck_fixed + transshipment + stockout + spoilage` below the pipeline-aware `(s, S)` starter (`0` pts). EWMA surge forecasting + full-truck consolidation + same-day transshipment + spoilage capping pushes `50–80+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "policy.py",
            "files": {
                "env.py": ("# [cal]\n" if cal else "") + _SUPPLY_ENV_PY,
                "policy.py": ("# [cal]\n" if cal else "") + _SUPPLY_STARTER_PY,
            },
            "readonly": ["env.py"], "editable": ["policy.py"],
            "visible_harness": _supply_harness(7720 if cal else 7710, 3, 80),
            "hidden_harness": _supply_harness(7820 if cal else 7810, 5, 100),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_agentic_ops", "agentic_ops", "agentic_planning", "python")
def opt_agentic_ops(r, b, d):
    return _make_opt_agentic(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_agentic_ops", "agentic_ops", "agentic_planning", "python")
def cal_opt_agentic_ops(r, b, d):
    return _make_opt_agentic(r, b, cal=True)


# =====================================================================
# 15. Safe-Rust Compact Vector ANN & Hybrid Retrieval (`retrieval_infra`, Rust)
# =====================================================================

_RUST_ANN_V0_STARTER = r'''#![forbid(unsafe_code)]

/// Build a compact search index of at most `max_bytes` bytes for `n` vectors of dimension `d`
/// (row-major `vecs[i*d .. (i+1)*d]`, unit-normalized embeddings).
/// Starter: 1-bit sign sketch (8 bytes/vec for d=64) -> scores 0.0 pts.
pub fn build_index(vecs: &[f32], n: usize, d: usize, max_bytes: usize) -> Vec<u8> {
    let bytes_per_vec = (d + 7) / 8;
    let mut out = Vec::with_capacity((8 + n * bytes_per_vec).min(max_bytes));
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(d as u32).to_le_bytes());
    for i in 0..n {
        for b in 0..bytes_per_vec {
            let mut mask = 0u8;
            for bit in 0..8 {
                let dim = b * 8 + bit;
                if dim < d && vecs[i * d + dim] >= 0.0 {
                    mask |= 1u8 << bit;
                }
            }
            out.push(mask);
        }
    }
    out
}

/// Search `index` for top-`k` maximum inner-product neighbors of `q`.
/// You may invoke `exact_dot(doc_id)` at most `max_probes` times to rerank promising candidates.
/// Return `k` distinct doc IDs in `0..n` ordered best-first.
pub fn query_index<F: FnMut(usize) -> f32>(
    index: &[u8],
    q: &[f32],
    k: usize,
    max_probes: usize,
    exact_dot: &mut F,
) -> Vec<usize> {
    let n = u32::from_le_bytes([index[0], index[1], index[2], index[3]]) as usize;
    let d = u32::from_le_bytes([index[4], index[5], index[6], index[7]]) as usize;
    let bpv = (d + 7) / 8;
    let mut qbits = vec![0u8; bpv];
    for b in 0..bpv {
        let mut mask = 0u8;
        for bit in 0..8 {
            let dim = b * 8 + bit;
            if dim < d && q[dim] >= 0.0 {
                mask |= 1u8 << bit;
            }
        }
        qbits[b] = mask;
    }
    let mut cands: Vec<(u32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let off = 8 + i * bpv;
        let mut dist = 0u32;
        for b in 0..bpv {
            dist += (index[off + b] ^ qbits[b]).count_ones();
        }
        cands.push((dist, i));
    }
    let probes = max_probes.min(n);
    cands.select_nth_unstable(probes.saturating_sub(1));
    let mut reranked: Vec<(f32, usize)> = cands[..probes]
        .iter()
        .map(|&(_, id)| (exact_dot(id), id))
        .collect();
    reranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    reranked.into_iter().take(k).map(|(_, id)| id).collect()
}
'''

_RUST_ANN_V1_STARTER = r'''#![forbid(unsafe_code)]

/// Build a compact hybrid dense+lexical search index of at most `max_bytes` bytes.
/// - `vecs`: `n * d` row-major unit-normalized dense document embeddings
/// - `doc_tokens`: for each doc `i`, slice of `(term_id, tf)` pairs (term_id in `0..vocab`)
/// - `idf`: IDF weight for each term `0..vocab`
/// True document relevance is `0.62 * dot(q_vec, d_vec) + 0.38 * norm_bm25(q_toks, d_toks)`.
/// Starter: dense-only 1-bit sign sketch (ignores lexical tokens -> 0.0 pts).
pub fn build_hybrid_index(
    vecs: &[f32],
    n: usize,
    d: usize,
    doc_tokens: &[Vec<(u16, u8)>],
    idf: &[f32],
    max_bytes: usize,
) -> Vec<u8> {
    let _ = (doc_tokens, idf);
    let bpv = (d + 7) / 8;
    let mut out = Vec::with_capacity((8 + n * bpv).min(max_bytes));
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(d as u32).to_le_bytes());
    for i in 0..n {
        for b in 0..bpv {
            let mut mask = 0u8;
            for bit in 0..8 {
                let dim = b * 8 + bit;
                if dim < d && vecs[i * d + dim] >= 0.0 {
                    mask |= 1u8 << bit;
                }
            }
            out.push(mask);
        }
    }
    out
}

/// Return top-`k` distinct doc IDs (best-first) using at most `max_probes` calls to `exact_score(doc_id)`.
pub fn query_hybrid_index<F: FnMut(usize) -> f32>(
    index: &[u8],
    q_vec: &[f32],
    q_tokens: &[u16],
    k: usize,
    max_probes: usize,
    exact_score: &mut F,
) -> Vec<usize> {
    let _ = q_tokens;
    let n = u32::from_le_bytes([index[0], index[1], index[2], index[3]]) as usize;
    let d = u32::from_le_bytes([index[4], index[5], index[6], index[7]]) as usize;
    let bpv = (d + 7) / 8;
    let mut qbits = vec![0u8; bpv];
    for b in 0..bpv {
        let mut mask = 0u8;
        for bit in 0..8 {
            let dim = b * 8 + bit;
            if dim < d && q_vec[dim] >= 0.0 {
                mask |= 1u8 << bit;
            }
        }
        qbits[b] = mask;
    }
    let mut cands: Vec<(u32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let off = 8 + i * bpv;
        let mut dist = 0u32;
        for b in 0..bpv {
            dist += (index[off + b] ^ qbits[b]).count_ones();
        }
        cands.push((dist, i));
    }
    let probes = max_probes.min(n);
    cands.select_nth_unstable(probes.saturating_sub(1));
    let mut reranked: Vec<(f32, usize)> = cands[..probes]
        .iter()
        .map(|&(_, id)| (exact_score(id), id))
        .collect();
    reranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    reranked.into_iter().take(k).map(|(_, id)| id).collect()
}
'''


def _rust_ann_v0_harness(seed: int, n_docs: int, n_queries: int, max_bytes: int, max_probes: int) -> str:
    return rf'''
mod opt;
use opt::{{build_index, query_index}};

struct Rng(u64);
impl Rng {{
    fn next_u64(&mut self) -> u64 {{
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0
    }}
    fn next_f32(&mut self) -> f32 {{
        let u1 = ((self.next_u64() & 0xFFFFFF) as f32 + 1.0) / 16777217.0;
        let u2 = ((self.next_u64() & 0xFFFFFF) as f32) / 16777216.0;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }}
}}

fn main() {{
    let mut rng = Rng({seed}u64);
    let n: usize = {n_docs};
    let d: usize = 64;
    let nq: usize = {n_queries};
    let k: usize = 10;
    let max_bytes: usize = {max_bytes};
    let max_probes: usize = {max_probes};

    // Anisotropic clustered embedding distribution (32 topic centroids + power-law dim variance + fine noise)
    let n_cent = 32usize;
    let mut dim_scale = vec![1.0f32; d];
    for j in 0..d {{
        dim_scale[j] = 1.0 / ((j as f32) * 0.14 + 1.0).powf(0.65);
    }}
    let mut cents = vec![0.0f32; n_cent * d];
    for c in 0..n_cent {{
        for j in 0..d {{
            cents[c * d + j] = rng.next_f32() * dim_scale[j];
        }}
    }}
    let mut vecs = vec![0.0f32; n * d];
    for i in 0..n {{
        let c = (rng.next_u64() as usize) % n_cent;
        let mut norm2 = 0.0f32;
        for j in 0..d {{
            let v = cents[c * d + j] + 0.55 * rng.next_f32() * dim_scale[j];
            vecs[i * d + j] = v;
            norm2 += v * v;
        }}
        let inv = 1.0 / norm2.sqrt().max(1e-8);
        for j in 0..d {{ vecs[i * d + j] *= inv; }}
    }}
    let mut queries = vec![0.0f32; nq * d];
    for qi in 0..nq {{
        let c = (rng.next_u64() as usize) % n_cent;
        let mut norm2 = 0.0f32;
        for j in 0..d {{
            let v = cents[c * d + j] + 0.50 * rng.next_f32() * dim_scale[j];
            queries[qi * d + j] = v;
            norm2 += v * v;
        }}
        let inv = 1.0 / norm2.sqrt().max(1e-8);
        for j in 0..d {{ queries[qi * d + j] *= inv; }}
    }}

    // Compute exact top-k ground truth & baseline 1-bit sign sketch Recall@10
    let mut gt: Vec<Vec<usize>> = Vec::with_capacity(nq);
    let bpv = d / 8;
    let mut base_bits = vec![0u8; n * bpv];
    for i in 0..n {{
        for b in 0..bpv {{
            let mut m = 0u8;
            for bit in 0..8 {{ if vecs[i * d + b * 8 + bit] >= 0.0 {{ m |= 1 << bit; }} }}
            base_bits[i * bpv + b] = m;
        }}
    }}
    let mut base_hits = 0usize;
    for qi in 0..nq {{
        let q = &queries[qi * d..(qi + 1) * d];
        let mut scores: Vec<(f32, usize)> = (0..n).map(|i| {{
            let v = &vecs[i * d..(i + 1) * d];
            let mut s = 0.0f32;
            for j in 0..d {{ s += q[j] * v[j]; }}
            (s, i)
        }}).collect();
        scores.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
        let topk: Vec<usize> = scores[..k].iter().map(|&(_, id)| id).collect();
        // Baseline SimHash + top max_probes rerank
        let mut qb = [0u8; 8];
        for b in 0..bpv {{
            let mut m = 0u8;
            for bit in 0..8 {{ if q[b * 8 + bit] >= 0.0 {{ m |= 1 << bit; }} }}
            qb[b] = m;
        }}
        let mut cands: Vec<(u32, usize)> = (0..n).map(|i| {{
            let mut dist = 0u32;
            for b in 0..bpv {{ dist += (base_bits[i * bpv + b] ^ qb[b]).count_ones(); }}
            (dist, i)
        }}).collect();
        cands.select_nth_unstable(max_probes - 1);
        let mut rr: Vec<(f32, usize)> = cands[..max_probes].iter().map(|&(_, id)| {{
            let v = &vecs[id * d..(id + 1) * d];
            let mut s = 0.0f32;
            for j in 0..d {{ s += q[j] * v[j]; }}
            (s, id)
        }}).collect();
        rr.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &id in rr.iter().take(k).map(|(_, id)| id) {{
            if topk.contains(&id) {{ base_hits += 1; }}
        }}
        gt.push(topk);
    }}
    let base_recall = (base_hits as f64) / ((nq * k) as f64);

    let index = build_index(&vecs, n, d, max_bytes);
    if index.len() > max_bytes {{
        println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"index_oversized({{}}>{{}})\"}}}}", index.len(), max_bytes);
        return;
    }}
    let mut cand_hits = 0usize;
    for qi in 0..nq {{
        let q = &queries[qi * d..(qi + 1) * d];
        let mut used_probes = 0usize;
        let mut exact_dot = |doc_id: usize| -> f32 {{
            used_probes += 1;
            if doc_id >= n || used_probes > max_probes {{ return f32::NEG_INFINITY; }}
            let v = &vecs[doc_id * d..(doc_id + 1) * d];
            let mut s = 0.0f32;
            for j in 0..d {{ s += q[j] * v[j]; }}
            s
        }};
        let res = query_index(&index, q, k, max_probes, &mut exact_dot);
        if used_probes > max_probes {{
            println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"exceeded_probe_budget\"}}}}");
            return;
        }}
        if res.len() != k {{
            println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"bad_result_len\"}}}}");
            return;
        }}
        let mut seen = Vec::with_capacity(k);
        for &id in &res {{
            if id >= n || seen.contains(&id) {{
                println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"invalid_or_dup_id\"}}}}");
                return;
            }}
            seen.push(id);
            if gt[qi].contains(&id) {{ cand_hits += 1; }}
        }}
    }}
    let cand_recall = (cand_hits as f64) / ((nq * k) as f64);
    let err_b = (1.0 - base_recall).max(1e-4);
    let err_c = (1.0 - cand_recall).max(1e-4);
    let ratio = err_b / err_c;
    let score = if cand_recall > base_recall + 0.005 {{
        ((100.0 * (1.0 - ratio.powf(-0.85))) * 100.0).round() / 100.0
    }} else {{
        0.0
    }};
    let ok = score > 0.0;
    println!(
        "{{{{\"ok\":{{}},\"score\":{{:.2}},\"passed\":{{}},\"total\":2,\"base_recall\":{{:.4}},\"cand_recall\":{{:.4}},\"index_bytes\":{{}},\"metric_name\":\"recall10\",\"metric_value\":{{:.4}}}}}}",
        ok, score, if ok {{ 2 }} else {{ 1 }}, base_recall, cand_recall, index.len(), cand_recall
    );
}}
'''


def _rust_ann_v1_harness(seed: int, n_docs: int, n_queries: int, max_bytes: int, max_probes: int) -> str:
    return rf'''
mod opt;
use opt::{{build_hybrid_index, query_hybrid_index}};

struct Rng(u64);
impl Rng {{
    fn next_u64(&mut self) -> u64 {{
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0
    }}
    fn next_f32(&mut self) -> f32 {{
        let u1 = ((self.next_u64() & 0xFFFFFF) as f32 + 1.0) / 16777217.0;
        let u2 = ((self.next_u64() & 0xFFFFFF) as f32) / 16777216.0;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }}
}}

fn main() {{
    let mut rng = Rng({seed}u64);
    let n: usize = {n_docs};
    let d: usize = 48;
    let vocab: usize = 1024;
    let nq: usize = {n_queries};
    let k: usize = 10;
    let max_bytes: usize = {max_bytes};
    let max_probes: usize = {max_probes};

    // 24 topics; each doc has dense embedding + 10 sparse terms (mix of topic terms + rare exact-match entity IDs!)
    let n_cent = 24usize;
    let mut cents = vec![0.0f32; n_cent * d];
    for i in 0..cents.len() {{ cents[i] = rng.next_f32(); }}
    let mut vecs = vec![0.0f32; n * d];
    let mut doc_tokens: Vec<Vec<(u16, u8)>> = Vec::with_capacity(n);
    let mut df = vec![0u32; vocab];
    let mut doc_lens = vec![0f32; n];
    for i in 0..n {{
        let c = (rng.next_u64() as usize) % n_cent;
        let mut norm2 = 0.0f32;
        for j in 0..d {{
            let v = cents[c * d + j] + 0.65 * rng.next_f32();
            vecs[i * d + j] = v;
            norm2 += v * v;
        }}
        let inv = 1.0 / norm2.sqrt().max(1e-8);
        for j in 0..d {{ vecs[i * d + j] *= inv; }}

        let mut toks: Vec<(u16, u8)> = Vec::new();
        let n_t = 8 + ((rng.next_u64() as usize) % 6);
        for t in 0..n_t {{
            let tid = if t < 4 {{
                // Topic-correlated term
                ((c * 24 + ((rng.next_u64() as usize) % 24)) % vocab) as u16
            }} else {{
                // Rare entity / code identifier term across whole vocab
                ((rng.next_u64() as usize) % vocab) as u16
            }};
            let tf = 1 + ((rng.next_u64() as u8) % 4);
            if let Some(slot) = toks.iter_mut().find(|x| x.0 == tid) {{
                slot.1 = slot.1.saturating_add(tf);
            }} else {{
                toks.push((tid, tf));
            }}
        }}
        toks.sort_by_key(|x| x.0);
        let mut dl = 0u32;
        for &(tid, tf) in &toks {{
            df[tid as usize] += 1;
            dl += tf as u32;
        }}
        doc_lens[i] = dl as f32;
        doc_tokens.push(toks);
    }}
    let avgdl: f32 = doc_lens.iter().sum::<f32>() / (n as f32);
    let idf: Vec<f32> = df.iter().map(|&c| (((n as f32) - (c as f32) + 0.5) / ((c as f32) + 0.5) + 1.0).ln()).collect();

    let bm25_norm = |q_toks: &[u16], doc_id: usize| -> f32 {{
        let dt = &doc_tokens[doc_id];
        let dl = doc_lens[doc_id];
        let mut raw = 0.0f32;
        let mut max_pos = 0.0f32;
        for &qt in q_toks {{
            let w = idf[qt as usize];
            max_pos += w;
            if let Ok(idx) = dt.binary_search_by_key(&qt, |x| x.0) {{
                let tf = dt[idx].1 as f32;
                raw += w * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / avgdl));
            }}
        }}
        if max_pos > 1e-6 {{ (raw / (max_pos * 1.4)).min(1.5) }} else {{ 0.0 }}
    }};
    let hybrid_score = |qv: &[f32], qt: &[u16], doc_id: usize| -> f32 {{
        let v = &vecs[doc_id * d..(doc_id + 1) * d];
        let mut dot = 0.0f32;
        for j in 0..d {{ dot += qv[j] * v[j]; }}
        0.58 * dot + 0.42 * bm25_norm(qt, doc_id)
    }};

    let mut q_vecs = vec![0.0f32; nq * d];
    let mut q_toks_all: Vec<Vec<u16>> = Vec::with_capacity(nq);
    for qi in 0..nq {{
        let src_doc = (rng.next_u64() as usize) % n;
        let c = (rng.next_u64() as usize) % n_cent;
        let mut norm2 = 0.0f32;
        for j in 0..d {{
            let v = 0.65 * vecs[src_doc * d + j] + 0.35 * cents[c * d + j] + 0.30 * rng.next_f32();
            q_vecs[qi * d + j] = v;
            norm2 += v * v;
        }}
        let inv = 1.0 / norm2.sqrt().max(1e-8);
        for j in 0..d {{ q_vecs[qi * d + j] *= inv; }}
        // 3-4 query tokens sampled from a relevant doc + topic
        let mut qt = Vec::new();
        let dt = &doc_tokens[src_doc];
        for s in 0..3.min(dt.len()) {{
            let pick = dt[(s * 2 + (rng.next_u64() as usize)) % dt.len()].0;
            if !qt.contains(&pick) {{ qt.push(pick); }}
        }}
        let extra = ((rng.next_u64() as usize) % vocab) as u16;
        if !qt.contains(&extra) {{ qt.push(extra); }}
        q_toks_all.push(qt);
    }}

    // Ground truth top-k scores + NDCG@10 evaluator + baseline dense-1bit SimHash NDCG@10
    let bpv = d / 8;
    let mut base_bits = vec![0u8; n * bpv];
    for i in 0..n {{
        for b in 0..bpv {{
            let mut m = 0u8;
            for bit in 0..8 {{ if vecs[i * d + b * 8 + bit] >= 0.0 {{ m |= 1 << bit; }} }}
            base_bits[i * bpv + b] = m;
        }}
    }}
    let mut idcgs = vec![0.0f64; nq];
    let mut gt_scores: Vec<Vec<(usize, f32)>> = Vec::with_capacity(nq);
    let mut base_ndcg_sum = 0.0f64;
    for qi in 0..nq {{
        let qv = &q_vecs[qi * d..(qi + 1) * d];
        let qt = &q_toks_all[qi];
        let mut sc: Vec<(f32, usize)> = (0..n).map(|i| (hybrid_score(qv, qt, i), i)).collect();
        sc.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top: Vec<(usize, f32)> = sc.iter().take(k).map(|&(s, id)| (id, s)).collect();
        let min_s = top.last().unwrap().1.min(0.0);
        let mut idcg = 0.0f64;
        for (rank, &(_, s)) in top.iter().enumerate() {{
            let gain = ((s - min_s + 0.05) as f64).max(0.0);
            idcg += gain / ((rank as f64) + 2.0).log2();
        }}
        idcgs[qi] = idcg.max(1e-9);
        // Baseline
        let mut qb = [0u8; 6];
        for b in 0..bpv {{
            let mut m = 0u8;
            for bit in 0..8 {{ if qv[b * 8 + bit] >= 0.0 {{ m |= 1 << bit; }} }}
            qb[b] = m;
        }}
        let mut cands: Vec<(u32, usize)> = (0..n).map(|i| {{
            let mut dist = 0u32;
            for b in 0..bpv {{ dist += (base_bits[i * bpv + b] ^ qb[b]).count_ones(); }}
            (dist, i)
        }}).collect();
        cands.select_nth_unstable(max_probes - 1);
        let mut rr: Vec<(f32, usize)> = cands[..max_probes].iter().map(|&(_, id)| (hybrid_score(qv, qt, id), id)).collect();
        rr.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut dcg = 0.0f64;
        for (rank, &(_, id)) in rr.iter().take(k).enumerate() {{
            if let Some(&(_, s)) = top.iter().find(|x| x.0 == id) {{
                let gain = ((s - min_s + 0.05) as f64).max(0.0);
                dcg += gain / ((rank as f64) + 2.0).log2();
            }}
        }}
        base_ndcg_sum += dcg / idcgs[qi];
        gt_scores.push(top);
    }}
    let base_ndcg = base_ndcg_sum / (nq as f64);

    let index = build_hybrid_index(&vecs, n, d, &doc_tokens, &idf, max_bytes);
    if index.len() > max_bytes {{
        println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"index_oversized({{}}>{{}})\"}}}}", index.len(), max_bytes);
        return;
    }}
    let mut cand_ndcg_sum = 0.0f64;
    for qi in 0..nq {{
        let qv = &q_vecs[qi * d..(qi + 1) * d];
        let qt = &q_toks_all[qi];
        let mut used_probes = 0usize;
        let mut exact_sc = |doc_id: usize| -> f32 {{
            used_probes += 1;
            if doc_id >= n || used_probes > max_probes {{ return f32::NEG_INFINITY; }}
            hybrid_score(qv, qt, doc_id)
        }};
        let res = query_hybrid_index(&index, qv, qt, k, max_probes, &mut exact_sc);
        if used_probes > max_probes || res.len() != k {{
            println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"bad_probes_or_len\"}}}}");
            return;
        }}
        let top = &gt_scores[qi];
        let min_s = top.last().unwrap().1.min(0.0);
        let mut seen = Vec::with_capacity(k);
        let mut dcg = 0.0f64;
        for (rank, &id) in res.iter().enumerate() {{
            if id >= n || seen.contains(&id) {{
                println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"invalid_or_dup_id\"}}}}");
                return;
            }}
            seen.push(id);
            if let Some(&(_, s)) = top.iter().find(|x| x.0 == id) {{
                let gain = ((s - min_s + 0.05) as f64).max(0.0);
                dcg += gain / ((rank as f64) + 2.0).log2();
            }}
        }}
        cand_ndcg_sum += dcg / idcgs[qi];
    }}
    let cand_ndcg = cand_ndcg_sum / (nq as f64);
    let err_b = (1.0 - base_ndcg).max(1e-4);
    let err_c = (1.0 - cand_ndcg).max(1e-4);
    let ratio = err_b / err_c;
    let score = if cand_ndcg > base_ndcg + 0.005 {{
        ((100.0 * (1.0 - ratio.powf(-0.85))) * 100.0).round() / 100.0
    }} else {{
        0.0
    }};
    let ok = score > 0.0;
    println!(
        "{{{{\"ok\":{{}},\"score\":{{:.2}},\"passed\":{{}},\"total\":2,\"base_ndcg\":{{:.4}},\"cand_ndcg\":{{:.4}},\"index_bytes\":{{}},\"metric_name\":\"ndcg10\",\"metric_value\":{{:.4}}}}}}",
        ok, score, if ok {{ 2 }} else {{ 1 }}, base_ndcg, cand_ndcg, index.len(), cand_ndcg
    );
}}
'''


def _make_opt_ann(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("compact-vector-ann" if b == 0 else "hybrid-sparse-dense-retrieval")
    if b == 0:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Safe Rust Compact Vector ANN Index (`opt.rs`, `#![forbid(unsafe_code)]`, {tag}, 100% HW-independent):\n"
            "Implement `build_index(vecs, n, d, max_bytes) -> Vec<u8>` and `query_index(index, q, k, max_probes, exact_dot) -> Vec<usize>` in `opt.rs`.\n"
            "- **Hard gate:** Safe Rust (`-D warnings`), `index.len() <= 112,000` bytes (`28 bytes/vec` for `N=4,000, D=64`), at most `45` exact oracle probes per query (`1.1%` of corpus!), returning `k=10` unique IDs across 120 unseen queries.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - ((1 - base_recall) / (1 - cand_recall))^(-0.85))` on Recall@10 above the 1-bit SimHash starter (`0` pts). Asymmetric Product Quantization (PQ), scalar SQ3/SQ4 + residual/PCA projection, or IVF-PQ pushes `60–90+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "rust", "scoring": "points", "solution_file": "opt.rs",
            "files": {"opt.rs": ("// [cal]\n" if cal else "") + _RUST_ANN_V0_STARTER},
            "editable": ["opt.rs"],
            "visible_harness": _rust_ann_v0_harness(8120 if cal else 8110, 2000, 60, 56000, 30),
            "hidden_harness": _rust_ann_v0_harness(8220 if cal else 8210, 4000, 120, 112000, 45),
            "visible_tests": 2, "total_tests": 2, "forbid_unsafe": True, "max_agent_turns": 5,
        }
    else:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Safe Rust Hybrid Dense+BM25 Retrieval Index (`opt.rs`, `#![forbid(unsafe_code)]`, {tag}, 100% HW-independent):\n"
            "Implement `build_hybrid_index(vecs, n, d, doc_tokens, idf, max_bytes) -> Vec<u8>` and `query_hybrid_index(index, q_vec, q_tokens, k, max_probes, exact_score) -> Vec<usize>` in `opt.rs`.\n"
            "- **Hard gate:** Safe Rust (`-D warnings`), `index.len() <= 112,000` bytes (`35 bytes/doc` for `N=3,200, D=48` + sparse terms), at most `40` exact hybrid score probes per query across 120 unseen queries.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - ((1 - base_ndcg) / (1 - cand_ndcg))^(-0.85))` on NDCG@10 above the dense-only SimHash starter (`0` pts). Compact inverted postings (quantized TF/IDF) + quantized dense sketches + hybrid candidate fusion pushes `60–90+` pts!\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "rust", "scoring": "points", "solution_file": "opt.rs",
            "files": {"opt.rs": ("// [cal]\n" if cal else "") + _RUST_ANN_V1_STARTER},
            "editable": ["opt.rs"],
            "visible_harness": _rust_ann_v1_harness(8320 if cal else 8310, 1600, 60, 56000, 28),
            "hidden_harness": _rust_ann_v1_harness(8420 if cal else 8410, 3200, 120, 112000, 40),
            "visible_tests": 2, "total_tests": 2, "forbid_unsafe": True, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_vector_ann", "vector_ann", "retrieval_infra", "rust")
def opt_vector_ann(r, b, d):
    return _make_opt_ann(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_vector_ann", "vector_ann", "retrieval_infra", "rust")
def cal_opt_vector_ann(r, b, d):
    return _make_opt_ann(r, b, cal=True)
