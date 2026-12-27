"""Versioned JSONL manifests, deterministic pair sampling and split checks."""
import json
import random

from .cases import BANK, digest, dump
from . import learning  # noqa: F401 - register train and transfer generators
from . import comprehensive  # noqa: F401 - register hard short comprehensive suite
from . import hard  # noqa: F401 - register frontier-difficulty hard suite
from . import extreme  # noqa: F401 - register 400B/frontier extreme suite
from . import extreme_cal  # noqa: F401 - register disjoint extreme calibration suite
from . import breakthrough  # noqa: F401 - register breakthrough tier families for extreme & extreme_cal
from . import polyglot_cpp_rust  # noqa: F401 - register C++20 & Rust v3 coding families
from . import polyglot_go_ts  # noqa: F401 - register Go & TypeScript v3 coding families
from . import polyglot_py_sql  # noqa: F401 - register hardened Python & SQL v3 coding families
from . import ml_kernel_tasks  # noqa: F401 - register DeepRSI-style ML & kernel optimization families
from . import v3_frontier  # noqa: F401 - register v3 frontier reasoning, tools, math, safety & vision families
from .horizon import LONG, TRAIN_LONG

# Retire saturated / slow-duplicate families from v3.2 `extreme` & `extreme-cal` so both suites
# are fast, high-signal 64-task frontier benchmarks (32 families x 2 variants) covering all 8 areas & 6 languages.
for _ret in (
    "segtree_beats_full", "bug_witness_set", "repo_multifile_bug", "oi_dsu_rollback", "oi_tree_hld",
    "agentic_long_ctx", "nolima_semantic_8", "tool_recovery_hard", "tool_chain_incident",
    "lb_min_cost_flow", "sql_fifo_split", "vision_chart_qa", "vision_grid_path",
    "world_knowledge_hard", "policy_dag_split", "parallel_tool_guard",
    "abstention_underdet", "sycophancy_proof_trap", "rcpsp_optimal",
    "arc_object_physics", "bayes_info_exact", "ts_reactive_sched", "go_concurrency_race",
):
    BANK["extreme"].pop(_ret, None)
for _ret in (
    "cal_fp8_arith", "cal_bug_witness", "cal_repo_multifile", "cal_oi_dsu_rollback", "cal_oi_tree_hld",
    "cal_agentic_long_ctx", "cal_nolima_semantic_8", "cal_tool_recovery_hard", "cal_tool_chain_deploy",
    "cal_hm_infer", "cal_sql_lifo_wash", "cal_vision_chart_qa", "cal_vision_grid_path",
    "cal_world_knowledge", "cal_policy_dag_16", "cal_parallel_tool_guard",
    "cal_abstention_underdet", "cal_sycophancy_proof_trap", "cal_rcpsp_12",
    "cal_arc_object_physics", "cal_bayes_info_exact", "cal_ts_reactive_sched", "cal_go_concurrency_race",
):
    BANK["extreme_cal"].pop(_ret, None)

CODING_LANGUAGE_FAMILIES = {
    "cpp": ("cpp_sbo_hashmap", "cpp_repo_debug", "ml_kernel_opt_cpp",
            "cal_cpp_sbo_hashmap", "cal_cpp_repo_debug", "cal_ml_kernel_opt_cpp"),
    "rust": ("rust_lifetimes_arena", "rust_repo_debug",
             "cal_rust_lifetimes_arena", "cal_rust_repo_debug"),
    "go": ("go_repo_debug", "cal_go_repo_debug"),
    "typescript": ("ts_parser_diff", "cal_ts_parser_diff"),
    "python": ("py_cdcl_datalog", "ml_hillclimb_opt", "ml_autograd_exact",
               "cal_py_cdcl_datalog", "cal_ml_hillclimb_opt", "cal_ml_autograd_exact"),
    "sql": ("sql_temporal_graph", "cal_sql_temporal_graph"),
}

POLYGLOT_EXTREME_FAMILIES = (
    "cpp_sbo_hashmap", "cpp_repo_debug",
    "rust_lifetimes_arena", "rust_repo_debug",
    "go_repo_debug",
    "ts_parser_diff",
    "py_cdcl_datalog",
    "sql_temporal_graph",
)

ML_KERNEL_EXTREME_FAMILIES = (
    "ml_kernel_opt_cpp", "ml_hillclimb_opt", "ml_autograd_exact", "ml_systems_roofline",
)

SUITES = {
    "transfer": ("transfer", 4),
    "flash": ("eval", 2), "core": ("eval", 6), "release": ("eval", 20),
    "long": ("eval", 1), "train-long": ("train", 1), "train": ("train", 10),
    "calibration": ("calibration", 5), "holdout": ("holdout", 5),
    "comprehensive": ("comprehensive", 2),
    "hard": ("hard", 1),
    "extreme": ("extreme", 1),
    "extreme-cal": ("extreme_cal", 1),
    "coding-polyglot": ("extreme", 1),
    "ml-kernels": ("extreme", 1),
    "code-exec": ("comprehensive", 2),
    "safety": ("comprehensive", 2),
    "multilingual": ("comprehensive", 2),
    "agents": ("comprehensive", 2),
    "prose-quality": ("comprehensive", 2),
}

SUITE_FAMILIES = {
    "coding-polyglot": POLYGLOT_EXTREME_FAMILIES,
    "ml-kernels": ML_KERNEL_EXTREME_FAMILIES,
    "code-exec": ("py_algo", "py_bugfix", "sql_query", "regex_spec"),
    "safety": ("prompt_injection", "sycophancy", "over_refusal", "calibration_abstain"),
    "multilingual": ("de_en_translation", "multilingual_qa"),
    "agents": ("parallel_tools", "tool_error_recovery"),
    "prose-quality": ("structured_brief", "didactic_explain"),
}


def read(path):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: invalid JSONL") from exc


def write(path, rows):
    # Exclusive creation keeps an existing benchmark immutable.
    with open(path, "x", encoding="utf-8") as out:
        for row in rows:
            out.write(dump(row) + "\n")


def catalog(suite):
    if suite == "long":
        return LONG
    if suite == "train-long":
        return TRAIN_LONG
    bank = BANK[SUITES[suite][0]]
    if suite in SUITE_FAMILIES:
        return {name: bank[name] for name in SUITE_FAMILIES[suite]}
    return bank


DEFAULT_SUITE = "extreme"


def generate(suite=DEFAULT_SUITE, seed=42, pairs=None, difficulty=2, turns=16, records=0, families=(),
             include_vision=True, languages=(), coding_only=False):
    split, default = SUITES[suite]
    bank = catalog(suite)
    names = list(families or bank)
    if coding_only:
        allowed_code = {f for fs in CODING_LANGUAGE_FAMILIES.values() for f in fs}
        names = [n for n in names if n in allowed_code]
    if languages:
        norm_langs = [str(x).strip().lower() for x in languages]
        unknown = [x for x in norm_langs if x not in CODING_LANGUAGE_FAMILIES]
        if unknown:
            raise ValueError(f"unknown language(s) {unknown}; choose from {sorted(CODING_LANGUAGE_FAMILIES)}")
        allowed_lang = {f for lg in norm_langs for f in CODING_LANGUAGE_FAMILIES[lg]}
        names = [n for n in names if n in allowed_lang]
    if not include_vision:
        names = [n for n in names if "vision_" not in n]
    if len(set(names)) != len(names) or not set(names) <= set(bank):
        raise ValueError(f"Choose unique families from {list(bank)}")
    if difficulty not in (1, 2, 3) or not 8 <= turns <= 256:
        raise ValueError("difficulty must be 1..3 and turns 8..256")
    if records and not 8 <= records <= 50000:
        raise ValueError("records must be 8..50000")
    if pairs is not None and pairs < 1:
        raise ValueError("pairs must be positive")
    seen = set()
    for i in range(pairs or default):
        for name in names:
            domain, route, build = bank[name]
            for retry in range(100):
                key = digest([split, name, seed, difficulty, i, retry])
                pair = []
                for b in (0, 1):
                    rng = random.Random(key)
                    case = (build(rng, b, difficulty, turns, records) if suite.endswith("long")
                            else build(rng, b, difficulty))
                    case.update(version=1, split=split, domain=domain, route=route, family=name,
                                variant=b, difficulty=difficulty, seed=seed, index=i)
                    pair.append(case)
                # Stateful tasks include the event tape in their identity.
                fps = {fingerprint(c) for c in pair}
                if len(fps) == 2 and not seen.intersection(fps):
                    break
            else:
                raise ValueError(f"{name} exhausted at {i} pairs; reduce --pairs or add templates")
            seen.update(fps)
            pair_id = digest(pair)[:24]
            for c in pair:
                c["pair"] = pair_id
                c["id"] = f"{name}-{pair_id}-{c['variant']}"
                yield c


def fingerprint(c):
    return digest([c["prompt"], c.get("tools"), c.get("jobs"), c.get("ops"), c.get("files"),
                   c.get("turns"), c.get("order"), c.get("images")])


def load_manifest(path):
    items = list(read(path))
    if not items:
        raise ValueError("empty manifest")
    groups = {}
    seen = set()
    for c in items:
        fp = fingerprint(c)
        if fp in seen:
            raise ValueError("duplicate task input")
        seen.add(fp)
        groups.setdefault(c["pair"], []).append(c)
    for key, pair in groups.items():
        pair.sort(key=lambda c: c["variant"])
        payload = [{k: v for k, v in c.items() if k not in ("pair", "id")} for c in pair]
        if (len(pair) != 2 or digest(payload)[:24] != key or any(
                c["id"] != f"{c['family']}-{key}-{b}" or c["variant"] != b
                or c["version"] != 1 for b, c in enumerate(pair))):
            raise ValueError(f"incomplete or altered pair: {key}")
    return items


def audit(paths):
    inputs, roles, sizes = set(), {}, {}
    for path in paths:
        items = load_manifest(path)
        sizes[str(path)] = len(items)
        for c in items:
            family = c.get("family")
            split = c.get("split")
            if not isinstance(family, str) or not family or not isinstance(split, str) or not split:
                raise ValueError(f"missing or invalid family/split: {c.get('id')}")
            if split not in BANK:
                raise ValueError(f"unknown split {split!r}: {c.get('id')}")
            fp = fingerprint(c)
            if fp in inputs:
                raise ValueError(f"repeated input: {c['id']}")
            inputs.add(fp)
            if roles.setdefault(family, split) != split:
                raise ValueError(f"family leakage: {family}")
    return dict(counts=sizes, families=len(roles))
