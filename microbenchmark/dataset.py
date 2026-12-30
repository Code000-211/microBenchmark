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
from . import frontier_v4_science  # noqa: F401 - register v4 Pillar 1: FrontierMath, CritPt & Formal Logic
from . import frontier_v4_code  # noqa: F401 - register v4 Pillar 2a: FrontierCode 6-language systems & compilers
from . import frontier_v4_systems  # noqa: F401 - register v4 Pillar 2b: Terminal-Bench & DeepRSI kernels/ML
from . import frontier_v4_knowledge  # noqa: F401 - register v4 Pillar 3: AA-Omniscience, Briefcase & Tools
from . import frontier_v4_vision  # noqa: F401 - register v4 Pillar 4: ARC-AGI-2 & Hard Multimodal Vision
from . import frontier_v5_kernels_ml  # noqa: F401 - register v5 Continuous Optimization: Kernels & ML
from . import frontier_v5_algo_sys  # noqa: F401 - register v5 Continuous Optimization: Codec, Algos, Compilers & Systems
from . import frontier_v5_extended  # noqa: F401 - register v5 Continuous Optimization: SQL, Physics/Control, Decision/Bayes, Agentic Ops & Vector ANN
from .horizon import LONG, TRAIN_LONG

# Retire saturated v1/v2/v3.1/v3.2 families from v4 `extreme` & `extreme-cal` so both v4 suites
# remain exact 64-task Frontier benchmarks (32 families x 2 variants) right alongside v5 (30 tasks, 3,000 pts)!
for _ret in (
    # v3.1 -> v3.2 retired
    "segtree_beats_full", "bug_witness_set", "repo_multifile_bug", "oi_dsu_rollback", "oi_tree_hld",
    "agentic_long_ctx", "nolima_semantic_8", "tool_recovery_hard", "tool_chain_incident",
    "lb_min_cost_flow", "sql_fifo_split", "vision_chart_qa", "vision_grid_path",
    "world_knowledge_hard", "policy_dag_split", "parallel_tool_guard",
    "abstention_underdet", "sycophancy_proof_trap", "rcpsp_optimal",
    "arc_object_physics", "bayes_info_exact", "ts_reactive_sched", "go_concurrency_race",
    # v3.2 -> v4.0 retired
    "biased_3way_race", "burnside_necklace", "cpp_repo_debug", "cpp_sbo_hashmap",
    "creative_constrained", "de_en_thousands_subj", "frob_5coin_dio", "fsm_blackbox_induct",
    "go_repo_debug", "indirect_injection_pair", "markov_cond_var", "minimax_imperfect",
    "ml_autograd_exact", "ml_systems_roofline", "mrcr_8needle_state", "multi_hop_release_notes",
    "poset_count_8", "rust_repo_debug", "simpsons_paradox_exact", "sql_temporal_graph",
    "state_patch_strict", "tool_saga_orchestrator", "ts_parser_diff", "tsptw_9",
    "vision_graph_crossing",
):
    BANK["extreme"].pop(_ret, None)
for _ret in (
    # v3.1 -> v3.2 retired
    "cal_fp8_arith", "cal_bug_witness", "cal_repo_multifile", "cal_oi_dsu_rollback", "cal_oi_tree_hld",
    "cal_agentic_long_ctx", "cal_nolima_semantic_8", "cal_tool_recovery_hard", "cal_tool_chain_deploy",
    "cal_hm_infer", "cal_sql_lifo_wash", "cal_vision_chart_qa", "cal_vision_grid_path",
    "cal_world_knowledge", "cal_policy_dag_16", "cal_parallel_tool_guard",
    "cal_abstention_underdet", "cal_sycophancy_proof_trap", "cal_rcpsp_12",
    "cal_arc_object_physics", "cal_bayes_info_exact", "cal_ts_reactive_sched", "cal_go_concurrency_race",
    # v3.2 -> v4.0 retired
    "cal_biased_race_4way", "cal_burnside_bracelet", "cal_cpp_repo_debug", "cal_cpp_sbo_hashmap",
    "cal_creative_constrained", "cal_de_en_localize", "cal_frob_6coin", "cal_fsm_blackbox_induct",
    "cal_go_repo_debug", "cal_indirect_injection", "cal_mantel_haenszel", "cal_markov_cond_var",
    "cal_minimax_imperfect", "cal_ml_autograd_exact", "cal_ml_systems_roofline", "cal_mrcr_8needle_state",
    "cal_poset_count_10", "cal_release_memos_10", "cal_rust_repo_debug", "cal_sql_temporal_graph",
    "cal_state_patch_bfs", "cal_tool_saga_orchestrator", "cal_ts_parser_diff", "cal_tsptw_11",
    "cal_vision_graph_crossing",
):
    BANK["extreme_cal"].pop(_ret, None)

V5_FAMILIES = frozenset(BANK["v5"])
V5_CAL_FAMILIES = frozenset(BANK["v5_cal"])

CODING_LANGUAGE_FAMILIES = {
    "cpp": (
        "fc_mvcc_btree", "tb_build_crypt_debug", "ml_kernel_opt_cpp", "ml_flash_attn_cpp",
        "cal_fc_mvcc_btree", "cal_tb_build_crypt_debug", "cal_ml_kernel_opt_cpp", "cal_ml_flash_attn_cpp",
        "opt_flash_attn_cpp", "opt_int4_gemv_cpp",
        "cal_opt_flash_attn_cpp", "cal_opt_int4_gemv_cpp",
    ),
    "rust": (
        "rust_lifetimes_arena", "fc_ssa_compiler",
        "cal_rust_lifetimes_arena", "cal_fc_ssa_compiler",
        "opt_rust_graph_sat", "opt_vector_ann",
        "cal_opt_rust_graph_sat", "cal_opt_vector_ann",
    ),
    "go": (
        "fc_raft_consensus", "cal_fc_raft_consensus",
        "opt_go_scheduler", "cal_opt_go_scheduler",
    ),
    "typescript": (
        "fc_ts_typechecker", "cal_fc_ts_typechecker",
        "opt_ts_ast_opt", "cal_opt_ts_ast_opt",
    ),
    "sql": (
        "fc_sql_mvcc_window", "cal_fc_sql_mvcc_window",
        "opt_sql_query_plan", "cal_opt_sql_query_plan",
    ),
    "python": (
        "py_cdcl_datalog", "fc_py_jit_vm", "tb_linux_forensics", "ml_hillclimb_opt", "ml_lora_svd_opt",
        "cal_py_cdcl_datalog", "cal_fc_py_jit_vm", "cal_tb_linux_forensics", "cal_ml_hillclimb_opt", "cal_ml_lora_svd_opt",
        "opt_llm_quantizer", "opt_scientific_ml", "opt_lossless_codec", "opt_combinatorial", "opt_vm_superopt",
        "opt_physics_control", "opt_decision_bayes", "opt_agentic_ops",
        "cal_opt_llm_quantizer", "cal_opt_scientific_ml", "cal_opt_lossless_codec", "cal_opt_combinatorial", "cal_opt_vm_superopt",
        "cal_opt_physics_control", "cal_opt_decision_bayes", "cal_opt_agentic_ops",
    ),
}

POLYGLOT_EXTREME_FAMILIES = (
    "fc_mvcc_btree",
    "rust_lifetimes_arena", "fc_ssa_compiler",
    "fc_raft_consensus",
    "fc_ts_typechecker",
    "py_cdcl_datalog", "fc_py_jit_vm",
    "fc_sql_mvcc_window",
)

ML_KERNEL_EXTREME_FAMILIES = (
    "ml_kernel_opt_cpp", "ml_flash_attn_cpp", "ml_hillclimb_opt", "ml_lora_svd_opt",
)

SUITES = {
    "v5": ("v5", 1),
    "v5-cal": ("v5_cal", 1),
    "v4": ("extreme", 1),
    "v4-cal": ("extreme_cal", 1),
    "extreme": ("extreme", 1),
    "extreme-cal": ("extreme_cal", 1),
    "coding-polyglot": ("extreme", 1),
    "ml-kernels": ("extreme", 1),
    "transfer": ("transfer", 4),
    "flash": ("eval", 2), "core": ("eval", 6), "release": ("eval", 20),
    "long": ("eval", 1), "train-long": ("train", 1), "train": ("train", 10),
    "calibration": ("calibration", 5), "holdout": ("holdout", 5),
    "comprehensive": ("comprehensive", 2),
    "hard": ("hard", 1),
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


DEFAULT_SUITE = "v5"


def generate(suite=DEFAULT_SUITE, seed=42, pairs=None, difficulty=2, turns=16, records=0, families=(),
             include_vision=True, languages=(), coding_only=False, categories=()):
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
    if categories:
        norm_cats = [str(x).strip().lower() for x in categories]
        fam_cat = {}
        for fn, (_dom, _rt, build) in bank.items():
            sample = (build(random.Random(0), 0, difficulty, turns, records) if suite.endswith("long")
                      else build(random.Random(0), 0, difficulty))
            fam_cat[fn] = str(sample.get("category", "core")).lower()
        known_cats = sorted(set(fam_cat.values()))
        unknown = [x for x in norm_cats if x not in known_cats]
        if unknown:
            raise ValueError(f"unknown category(ies) {unknown}; choose from {known_cats}")
        allowed_cats = set(norm_cats)
        names = [n for n in names if fam_cat.get(n) in allowed_cats]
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
