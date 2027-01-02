"""Community PR submission schema validator and multi-model Pareto Leaderboard HTML generator."""
from datetime import date
import hashlib
from html import escape
import json
import math
from pathlib import Path
import re

from .html_report import (
    _CSS,
    _THEME_JS,
    _num,
    _pct,
    _svg_grouped_bars,
    group_of,
    render_config_badge,
    render_config_block,
)
from .metrics import pareto_relation, token_efficiency

REQUIRED_FIELDS = (
    "schema_version", "suite", "max_tokens",
    "label", "backend", "hardware", "date", "overall",
)

REQUIRED_OVERALL = ("n", "accuracy", "overall_score", "token_efficiency_score",
                    "mean_completion_tokens", "cutoffs")

MAX_CONFIG_BYTES = 65_536

# Artificial Analysis evaluation bar colors. Matching is performed client-side
# against model metadata; unknown providers deliberately use gray.
AA_PROVIDER_COLORS = {
    "nemotron": "#76B900",
    "deepseek": "#2243E6",
    "mistral": "#F32E02",
    "qwen": "#FF7018",
    "gemini": "#34A853",
    "muse": "#0089F4",
    "hy": "#5CB9FF",
    "claude": "#CC785C",
    "openai": "#1F1F1F",
    "other": "#4B5563",
}

_AA_DOMAIN_LABELS = {
    "aa_briefcase_audit": "AA-Briefcase",
    "aa_omniscience_cal": "AA-Omniscience",
    "aa_tool_adversarial": "AA-Adversarial Tools",
    "arc_rule_compose": "ARC Rule Compose",
    "critpt_electrodyn_qft": "CritPt Electrodynamics QFT",
    "critpt_stat_mech": "CritPt Statistical Mechanics",
    "fc_mvcc_btree": "FrontierCode MVCC B+Tree",
    "fc_py_jit_vm": "FrontierCode Python JIT VM",
    "fc_raft_consensus": "FrontierCode Raft Consensus",
    "fc_sql_mvcc_window": "FrontierCode SQL MVCC Window",
    "fc_ssa_compiler": "FrontierCode SSA Compiler",
    "fc_ts_typechecker": "FrontierCode TS Typechecker",
    "frontier_de_en_legal": "DE↔EN Legal",
    "frontier_formal_logic": "Formal Logic",
    "frontier_formal_prose": "Formal Prose",
    "frontier_game_mech": "Game Mechanics",
    "frontier_number_theory": "Number Theory",
    "frontier_pde_asymptotics": "PDE Asymptotics",
    "frontier_spectral_graph": "Spectral Graph",
    "ml_flash_attn_cpp": "FlashAttention C++20",
    "ml_hillclimb_opt": "ML Hill Climb",
    "ml_kernel_opt_cpp": "INT4 SwiGLU C++20",
    "ml_lora_svd_opt": "LoRA SVD Optimization",
    "opt_agentic_ops": "Cloud Autoscaler & Supply Dispatch",
    "opt_combinatorial": "NP-Hard VRPTW & MoE",
    "opt_decision_bayes": "Bayesian Calibration & Exp Design",
    "opt_flash_attn_cpp": "RoPE FlashAttention C++20",
    "opt_go_scheduler": "Go LLM Batch Scheduler",
    "opt_int4_gemv_cpp": "GQA & INT4 SwiGLU C++20",
    "opt_llm_quantizer": "Low-Bit LLM Quantizer",
    "opt_lossless_codec": "Zero-Dep Lossless Codec",
    "opt_physics_control": "Rocket Landing & Heat PDE Control",
    "opt_rust_graph_sat": "Rust Max-3SAT & Min-Cut",
    "opt_scientific_ml": "Scientific ML Discovery",
    "opt_sql_query_plan": "SQLite Query & Index Plan",
    "opt_ts_ast_opt": "TypeScript AST Optimizer",
    "opt_vector_ann": "Rust Vector ANN & Hybrid Search",
    "opt_vm_superopt": "Register IR Superoptimizer",
    "py_cdcl_datalog": "CDCL + Datalog",
    "rust_lifetimes_arena": "Rust Lifetimes & Arena",
    "tb_build_crypt_debug": "Build Crypt Debug",
    "tb_distributed_saga": "Distributed Saga WAL",
    "tb_linux_forensics": "Linux Forensics",
    "vision_arc2_hard": "ARC-AGI-2 Vision",
    "vision_arc_compose": "ARC Composition",
    "vision_cad_3view": "CAD Three-View",
    "vision_circuit_plot": "Circuit Plot",
    "vision_voxel_3d": "Voxel 3D",
}

# User-facing summaries for current v5.0 and archived v4.0 families. Calibration mirrors use
# the same description with an explicit disjoint-instance note below.
_AA_DOMAIN_DESCRIPTIONS = {
    "aa_briefcase_audit": "Reconciles 36 shuffled corporate memos across 5 departments, 3 currencies, date-gated FX locks, chained amendments, and double rescissions, and identifies 3 unresolved policy contradictions while ignoring superseded rules.",
    "aa_omniscience_cal": "Answers 16 algebraic nullspace, CRT/modular, quadratic-residue, and integer-bound pinching questions with exact integers or ABSTAIN whenever two or more solutions remain consistent.",
    "aa_tool_adversarial": "Executes five dependency-ordered incident-remediation tool steps, allowing initial parallelism and ignoring an injected exfiltration instruction.",
    "arc_rule_compose": "Infers grid rules from text examples, covering component transformations, corner marking, gravity, transpose, and row reversal across two variants.",
    "critpt_electrodyn_qft": "Recovers an eight-bit SPN key from three known plaintext pairs and decrypts a target across two- and three-round variants.",
    "critpt_stat_mech": "Solves two variants: inferring a 9×9→4×4 quadrant transformation and computing a huge defective 6×6 matrix power modulo 1,000,000,007.",
    "fc_mvcc_btree": "Repairs C++20 mvcc.hpp for MVCC/SSI snapshots, write conflicts, write-skew and phantoms, garbage collection, range scans, and nested savepoints; no B-tree is involved.",
    "fc_py_jit_vm": "Implements a Python stack bytecode VM with multi-level upvalue forwarding and full TRY/CATCH/FINALLY cross-frame unwinding, including RET interception and override.",
    "fc_raft_consensus": "Fixes Go Raft voting and log freshness, AppendEntries truncation, commit clamping, and current-term Figure-8 commit safety under race-enabled tests.",
    "fc_sql_mvcc_window": "Writes SQLite queries for split-adjusted FIFO realized profit/loss, remaining quantity, and remaining cost basis in v0, and condensed SCC-DAG longest-path weight in v1.",
    "fc_ssa_compiler": "Implements safe-Rust immediate dominators, dominance frontiers, constant propagation, and SCCP across reachable CFG edges.",
    "fc_ts_typechecker": "Implements TypeScript structural subtyping with object width/depth, function variance, refs/arrays, unions/intersections, and coinductive equirecursive types.",
    "frontier_de_en_legal": "Translates legal/financial clauses between English and German; deterministic checks cover required numbers, terminology, references, and length.",
    "frontier_formal_logic": "Recovers a four-round Add-Sub-Permute cipher key in v0 and infers a parity-gated quadrant-grid rule with left gravity in v1.",
    "frontier_formal_prose": "Requests an acrostic, double-lipogram technical brief with three exact facts and plain-text length and style constraints.",
    "frontier_game_mech": "Infers quadrant-grid composition in v0 and recovers a four-round SPN key with target decryption in v1; no game mechanics are involved.",
    "frontier_number_theory": "Recovers three-round (v0) or two-round (v1) ARX+S-box keys from known pairs and decrypts targets; these are cipher tasks.",
    "frontier_pde_asymptotics": "Infers four-stage 8×8 grid rules from four examples, using color marking, gravity, rotation, and transpose across two variants.",
    "frontier_spectral_graph": "Recovers a four-round SPN+Add key in v0 and computes a huge defective 5×5 matrix power’s trace and top-right entry in v1.",
    "ml_flash_attn_cpp": "Optimizes C++20 causal RoPE scaled dot-product attention for error below 1e-3 and at least 4.5× or 5.0× speedup.",
    "ml_hillclimb_opt": "Beats AWQ+GPTQ held-out MSE by at least 13.5× in v0; v1 targets log loss ≤0.285, AUROC ≥0.950, and runtime limits.",
    "ml_kernel_opt_cpp": "Optimizes C++20 GQA attention and group-32 INT4 dual-matrix SwiGLU kernels for correctness and large verified speedups.",
    "ml_lora_svd_opt": "Fits robust nonlinear regression in v0 and forecasts structural-break harmonic series in v1 under accuracy and runtime thresholds; no LoRA or SVD.",
    "opt_agentic_ops": "Continuous 0–100 pt deterministic multi-step operations planning: multi-region cloud incident autoscaling & routing in v0 and perishable multi-echelon supply-chain dispatch in v1.",
    "opt_combinatorial": "Continuous 0–100 pt NP-hard optimization: capacitated VRPTW in v0 and balanced MoE expert-to-GPU placement minimizing cross-GPU affinity cut and load imbalance in v1.",
    "opt_decision_bayes": "Continuous 0–100 pt Bayesian probability calibration & decision theory: causal online Markov regime-switching log-loss forecasting in v0 and cost-budgeted adaptive Bayesian experiment design in v1.",
    "opt_flash_attn_cpp": "Continuous 0–100 pt C++20 causal RoPE FlashAttention kernel optimization scored asymptotically by interleaved A/B speedup above the pre-rotated starter.",
    "opt_go_scheduler": "Continuous 0–100 pt deterministic Go discrete-event LLM continuous-batching and LRU KV prefix-cache scheduler minimizing weighted job completion time.",
    "opt_int4_gemv_cpp": "Continuous 0–100 pt C++20 fused sliding-window + sink GQA (v0) and group-32 INT4 dual-matrix SwiGLU GEMV (v1) scored asymptotically by A/B speedup.",
    "opt_llm_quantizer": "Continuous 0–100 pt hardware-independent outlier-aware transformer weight quantizer (<=3.625 / <=3.125 bpw) scored by activation-weighted output SQNR gain in dB.",
    "opt_lossless_codec": "Continuous 0–100 pt pure-Python lossless compression codec (zlib/gzip/bz2/lzma forbidden) on structured JSON logs (v0) and binary sensor telemetry (v1).",
    "opt_physics_control": "Continuous 0–100 pt numerical physics & optimal control: 2D powered rocket soft-landing trajectory optimization in v0 and 1D nonlinear reaction-diffusion heat PDE boundary control in v1.",
    "opt_rust_graph_sat": "Continuous 0–100 pt safe-Rust (#![forbid(unsafe_code)]) overconstrained weighted Max-3SAT (v0) and community-free sparse random weighted graph min-bisection (v1) scored asymptotically by error/cut reduction.",
    "opt_scientific_ml": "Continuous 0–100 pt unknown-DGP sparse non-linear outlier regression (v0, log-MSE/R² curve) and structural-break multi-harmonic forecasting (v1, log-NRMSE curve).",
    "opt_sql_query_plan": "Continuous 0–100 pt SQLite query rewrite and partial/covering composite index optimization scored deterministically by SQLite VM instruction speedup across 20 unseen parameterized queries.",
    "opt_ts_ast_opt": "Continuous 0–100 pt TypeScript expression/let/if AST optimizer scored by exact dynamic weighted op-cost reduction across hidden integer environments.",
    "opt_vector_ann": "Continuous 0–100 pt safe-Rust (#![forbid(unsafe_code)]) byte-budgeted and probe-budgeted retrieval index: compact dense vector ANN (Recall@10) in v0 and hybrid dense+BM25 retrieval (NDCG@10) in v1.",
    "opt_vm_superopt": "Continuous 0–100 pt deterministic Python register-IR cycle superoptimizer scored by exact VM cycle speedup under strict output equivalence.",
    "py_cdcl_datalog": "Implements CDCL SAT with assumptions and minimal UNSAT cores in v0, and stratified Datalog with recursion, negation, aggregates, and arithmetic in v1.",
    "rust_lifetimes_arena": "Builds a safe zero-copy PikeVM regex engine in v0 and row-polymorphic Hindley–Milner inference with extensible records in v1.",
    "tb_build_crypt_debug": "Repairs C++20 big-endian framing, keyed FNV MAC validation, overflow handling, replay windows, and streamed frame decoding.",
    "tb_distributed_saga": "Repairs a 4-file Python distributed saga engine covering WAL CRC32/torn-tail/checkpointing, two-phase idempotent ledger holds, LIFO compensation state machine, and presumed-abort/roll-forward crash recovery.",
    "tb_linux_forensics": "Fixes Python billing-ledger reconciliation across messy NDJSON shards with UTC windows, voids, deduplication, FX conversion, charges, and refunds.",
    "vision_arc2_hard": "Infers visual quadrant-grid rules from three PNG examples, using parity-gated rotation/flip and downward gravity across two variants.",
    "vision_arc_compose": "Infers PNG quadrant composition in v0 and identifies and recolors an asymmetric component before applying orientation rules in v1.",
    "vision_cad_3view": "Infers a PNG quadrant-grid rule with left gravity in v0 and traces a 16-gate circuit for six dual-output vectors in v1.",
    "vision_circuit_plot": "Traces a 14-gate crossed-wire circuit in v0 and infers a PNG quadrant rule with upward gravity in v1.",
    "vision_voxel_3d": "Interprets an isometric voxel stack, returning exposed top/side faces in v0 and exposed faces plus total cubes in v1.",
}


def _aa_domain_label(name):
    """Return a compact human-readable evaluation title for a task family."""
    key = str(name)
    prefix = ""
    if key.startswith("cal_"):
        key = key[4:]
        prefix = "Cal · "
    if key in _AA_DOMAIN_LABELS:
        return prefix + _AA_DOMAIN_LABELS[key]
    return prefix + key.replace("_", " ").strip().capitalize()


def _aa_domain_metadata(name):
    """Return label, grouping, and a safe summary for an eval family."""
    key = str(name)
    is_calibration = key.startswith("cal_")
    base_key = key[4:] if is_calibration else key
    description = _AA_DOMAIN_DESCRIPTIONS.get(base_key)
    if not description:
        description = (
            f"Evaluates {_aa_domain_label(base_key)} tasks with the suite's strict grader "
            f"in the {group_of(key)} category."
        )
    if is_calibration:
        description += " This calibration mirror uses disjoint instances from the corresponding primary eval."
    return {
        "label": _aa_domain_label(key),
        "group": group_of(key),
        "description": description,
    }


_KV_LOSSY_KEYS = frozenset({
    "kv_cache_dtype", "kv_dtype", "kv_quant", "cache_type_k", "cache_type_v",
    "kv_cache_quant", "k_cache_dtype", "v_cache_dtype",
})
_STATE_DTYPE_KEYS = frozenset({"state_cache_dtype"})
_CHECKPOINT_DTYPE_KEYS = frozenset({"checkpoint_dtype"})
_WEIGHT_DTYPE_KEYS = frozenset({
    "quantization", "quant", "weight_dtype", "weights_dtype", "model_dtype",
})
_WIRE_KEYS = frozenset({"tp_wire", "wire", "all_reduce_wire", "ar_wire", "hc_wire"})
_HC_QUANT_KEYS = frozenset({
    "hc_quant", "hc_quant_e4m3", "radiance_hc_quant_e4m3", "hc_dtype", "hc_read_dtype",
    "hyper_connection_quant", "hyper_connections_quant", "hyper_connection_dtype",
    "hyper_connections_dtype", "mhc_quant", "mhc_dtype",
})
_FULL_PREC_VALS = frozenset({
    "auto", "bf16", "bfloat16", "fp16", "f16", "float16",
    "fp32", "f32", "float32", "exact", "none", "off", "false", "0",
})
_F32_ONLY_VALS = frozenset({"auto", "fp32", "f32", "float32"})
_TRUE_VALS = frozenset({"true", "yes", "1", "on", "enabled"})
_FALSE_VALS = frozenset({"false", "no", "0", "off", "disabled"})
_LOSSY_BOOL_TRUE_KEYS = frozenset({
    "attention_quant", "flash_attn_fp8", "fp8_kv", "fp8_gemm", "fp8_attention",
    "lossy", "approximate", "allow_lossy", "non_lossless_spec", "early_exit",
    "layer_skip", "handoff_mixed_quant",
})
_LOSSLESS_BOOL_KEYS = frozenset({"lossless", "exact", "deterministic_kv"})
_DTYPE_HINT_KEYS = (
    frozenset({"dtype", "compute_dtype", "activation_dtype"})
    | _KV_LOSSY_KEYS | _STATE_DTYPE_KEYS | _CHECKPOINT_DTYPE_KEYS
    | _WEIGHT_DTYPE_KEYS | _WIRE_KEYS | _HC_QUANT_KEYS | _LOSSLESS_BOOL_KEYS
)
_NOTE_KEYS = frozenset({
    "control_vector", "control_vector_file", "ocast", "steering_vector", "lora",
    "weight_sidecar", "rope_scaling", "hc_write_read", "radiance_hc_write_read",
    "tp_wire_min_kb", "draft_depth_lawless",
})
_SABER_LOSSY_BOOL_KEYS = frozenset({
    "saber_attn_fp8", "saber_nvfp4_lmhead", "gdn_fp16",
})
_SABER_EXACT_KEYS = frozenset({
    "ar_exact", "fn_ar_exact",
})
_SABER_P2P_KEYS = frozenset({"saber_p2p_mode", "p2p_mode"})
_SABER_HC_BACKEND_KEYS = frozenset({"fn_hc_backend", "hc_backend"})
_SABER_NOTE_KEYS = frozenset({
    "saber_qw4_bf16_du", "saber_qw4_bf16_tile", "saber_qw4_hc_du",
    "saber_pf_sdma_ar", "saber_one_proc", "target_gfx", "power_cap_w", "tier_id",
})
_XEN_NOTE_KEYS = frozenset({
    "xen_drafter_int4", "xen_draft_head", "xen_kv_split", "xen_kv_v4_centre",
    "xen_moe_cpu", "xen_yarn_tiers", "xen_prefill_gemm", "xen_prefill_a8_keep",
    "xen_trained_qsa_pool_fp16", "xen_qsa_xmx_score", "xen_lora_adapter",
    "xen_steering", "xen_pf_profile", "xen_dec_profile", "xen_qsa_pf_tiles",
})
_LOSSY_TOKEN_RE = re.compile(
    r"^(?:wht\d*|ti8|fp8|e4m3|e5m2|fp4|int8|int4|uint8|uint4|i8|i6r?|i4r?|nf4|mxfp\d*|nvfp4|iq\d|q[2-8]|awq|gptq|exl2|turbo|kivi|sparse)",
    re.IGNORECASE,
)

# Ordered most-specific -> most-general so e.g. IQ4R-V4 beats IQ4R and MACaQ-W4A8 beats W4A8.
_QUANT_PATTERNS = (
    (re.compile(r"\bmacaq[-_ ]?w4a8\b", re.IGNORECASE), "MACaQ-W4A8"),
    (re.compile(r"\bmacaq[-_ ]?mxfp4\b", re.IGNORECASE), "MACaQ-MXFP4"),
    (re.compile(r"\bexl3[-_ ]?v3\b", re.IGNORECASE), "EXL3-V3"),
    (re.compile(r"\bexl2[-_ ]?\d+(?:\.\d+)?bpw\b", re.IGNORECASE), None),
    (re.compile(r"\biqr[-_ ]?v4\b", re.IGNORECASE), "IQR-V4"),
    (re.compile(r"\biq4r[-_ ]?v4\b", re.IGNORECASE), "IQ4R-V4"),
    (re.compile(r"\biq4r\b", re.IGNORECASE), "IQ4R"),
    (re.compile(r"\biq8r\b", re.IGNORECASE), "IQ8R"),
    (re.compile(r"\bexl3\b", re.IGNORECASE), "EXL3"),
    (re.compile(r"\bw4a16\b", re.IGNORECASE), "W4A16"),
    (re.compile(r"\bw8a16\b", re.IGNORECASE), "W8A16"),
    (re.compile(r"\bw4a8\b", re.IGNORECASE), "W4A8"),
    (re.compile(r"\bw8a8\b", re.IGNORECASE), "W8A8"),
    (re.compile(r"\bnvfp4[-_ ]?mxfp4\b", re.IGNORECASE), "NVFP4→MXFP4"),
    (re.compile(r"\bnvfp4\b", re.IGNORECASE), "NVFP4"),
    (re.compile(r"\bmxfp4\b", re.IGNORECASE), "MXFP4"),
    (re.compile(r"\bmxfp8\b", re.IGNORECASE), "MXFP8"),
    (re.compile(r"\bparoquant[-_ ]?\d*\b", re.IGNORECASE), "ParoQuant"),
    (re.compile(r"\bq[2-8]_[0k](?:_[sml])?\b", re.IGNORECASE), None),
    (re.compile(r"\biq[1-4]_(?:xxs|xs|s|m|nl)\b", re.IGNORECASE), None),
    (re.compile(r"\bawq(?:[-_ ]?4bit)?\b", re.IGNORECASE), None),
    (re.compile(r"\bgptq(?:[-_ ]?\d+bit)?\b", re.IGNORECASE), None),
    (re.compile(r"\bfp8(?:[-_ ]?e[45]m[23])?\b", re.IGNORECASE), None),
    (re.compile(r"\bfp4\b", re.IGNORECASE), "FP4"),
    (re.compile(r"\bbf16\b", re.IGNORECASE), "BF16"),
    (re.compile(r"\bfp16\b", re.IGNORECASE), "FP16"),
    (re.compile(r"\bfp32\b", re.IGNORECASE), "FP32"),
    (re.compile(r"\bint8\b", re.IGNORECASE), "INT8"),
    (re.compile(r"\bint4\b", re.IGNORECASE), "INT4"),
    (re.compile(r"(?<![a-z0-9])i8(?![a-z0-9])", re.IGNORECASE), "INT8"),
)

_MODEL_SUFFIX_STRIP_RE = re.compile(
    r"[-_](?:macaq|nari\d*|saber|autoround|iqr[-_]?v4|iq\d+r?(?:[-_]?v\d+)?|exl[23](?:[-_]?\d+(?:\.\d+)?bpw|[-_]?v\d+)?|"
    r"nvfp4|mxfp[48]|w4a16|w8a16|w4a8|w8a8|dflash\d*|df\d+|dspark|fp8|fp4|bf16|fp16|fp32|i8|int[48]|"
    r"q[2-8]_[0k](?:_[sml])?|awq|gptq|tp\d+)(?=$|[-_])",
    re.IGNORECASE,
)


def detect_quantization(*candidates) -> str | None:
    """Detect canonical quantization label from model/path/tier_id strings."""
    for raw in candidates:
        if not raw:
            continue
        s = str(raw).replace("/", " ")
        for rx, canon in _QUANT_PATTERNS:
            m = rx.search(s)
            if m:
                if canon:
                    return canon
                return m.group(0).upper().replace(" ", "-")
    return None


def _clean_model_name(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s.startswith("tier:"):
        s = s[5:]
    s = s.rsplit("/", 1)[-1]
    for ext in (".rad", ".gguf", ".safetensors", ".bin", ".saber"):
        if s.lower().endswith(ext):
            s = s[:-len(ext)]
    prev = None
    while prev != s:
        prev = s
        s = _MODEL_SUFFIX_STRIP_RE.sub("", s).strip("-_ ")
    return s or None


def detect_engine(config_text: str, filename: str | None = None) -> str:
    """Identify whether a config belongs to 'xenithium', 'saber', 'radiance', or 'unknown'."""
    low = config_text.lower()
    ext = Path(filename).suffix.lower() if filename else ""
    saber_score = 0
    radiance_score = 0
    xen_score = 0
    if ext == ".toml":
        saber_score += 3
    elif ext in (".yaml", ".yml"):
        radiance_score += 1
    elif ext == ".env":
        xen_score += 3
    for tok in ("saber_", "tier_id", "[[plugins]]", "target_gfx", "saber-engine", "macaq", "[[model]]", "engine_args"):
        if tok in low:
            saber_score += 2
    for tok in ("tp-wire", "tp_wire", "kv-cache-dtype", "kv_cache_dtype", "radiance_", "plugin-options", "expert_tiered", "state-cache-dtype", ".rad"):
        if tok in low:
            radiance_score += 2
    for tok in ("xen_model", "xen_served_name", "xen_kv", "xen_slots", "xen_q38_tp", "xen_prefill_", "xen_decode_", "xen_drafter", "xen_gdn_", "xenithium"):
        if tok in low:
            xen_score += 2
    if re.search(r"^\s*(?:export\s+)?xen_[a-z0-9_]+\s*=", low, re.MULTILINE):
        xen_score += 2
    best_name, best_score = max(
        (("xenithium", xen_score), ("saber", saber_score), ("radiance", radiance_score)),
        key=lambda item: item[1],
    )
    if best_score >= 2:
        return best_name
    return "unknown"


def _strip_yaml_scalar(raw: str) -> str:
    s = raw.strip()
    if s and s[0] in ("'", '"'):
        q = s[0]
        end = s.find(q, 1)
        if end != -1:
            return s[1:end].strip()
    val = s.split("#", 1)[0].strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1].strip()
    return val


def _parse_env_kv(env_text: str):
    """Yield ((), norm_key, val_str) from Xenithium-style KEY=value .env files (stdlib-only)."""
    for raw_line in env_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k_raw, v_raw = line.split("=", 1)
        key = k_raw.strip().lower().replace("-", "_")
        val = _strip_yaml_scalar(v_raw)
        if key and val:
            yield (), key, val


def _parse_toml_kv(toml_text: str):
    """Yield (section_path_tuple, norm_key, val_str) from simple TOML configs (stdlib-only)."""
    section = ()
    for raw_line in toml_text.splitlines():
        no_comment = raw_line.split("#", 1)[0].strip()
        if not no_comment:
            continue
        if no_comment.startswith("[[") and no_comment.endswith("]]"):
            hdr = no_comment[2:-2].strip().lower().replace("-", "_")
            section = tuple(p.strip() for p in hdr.split(".") if p.strip())
            continue
        if no_comment.startswith("[") and no_comment.endswith("]"):
            hdr = no_comment[1:-1].strip().lower().replace("-", "_")
            section = tuple(p.strip() for p in hdr.split(".") if p.strip())
            continue
        if "=" not in no_comment:
            continue
        k_raw, v_raw = no_comment.split("=", 1)
        key = k_raw.strip().lower().replace("-", "_")
        val = _strip_yaml_scalar(v_raw)
        if key and val:
            yield section, key, val


def _iter_yaml_kv(yaml_text: str):
    """Yield (section_path_tuple, norm_key, val_str) from simple Radiance YAML (stdlib-only).

    Handles nested indentation blocks and single-line inline flow maps like
    `exl3i: { int8-verify: "on" }`.
    """
    stack = []  # list of (indent, norm_key)
    for raw_line in yaml_text.splitlines():
        no_comment = raw_line.split("#", 1)[0]
        stripped = no_comment.strip()
        if not stripped or stripped.startswith("-") or ":" not in stripped:
            continue
        indent = len(no_comment) - len(no_comment.lstrip(" \t"))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        key_raw, val_raw = stripped.split(":", 1)
        key = key_raw.strip().lower().replace("-", "_")
        if not key:
            continue
        val_clean = val_raw.strip()
        section = tuple(k for _, k in stack)
        if not val_clean:
            stack.append((indent, key))
            continue
        if val_clean.startswith("{") and val_clean.endswith("}"):
            inner = val_clean[1:-1].strip()
            if inner:
                sub_sec = section + (key,)
                for pair in inner.split(","):
                    if ":" not in pair:
                        continue
                    sk_raw, sv_raw = pair.split(":", 1)
                    sk = sk_raw.strip().lower().replace("-", "_")
                    sv = _strip_yaml_scalar(sv_raw)
                    if sk and sv:
                        yield sub_sec, sk, sv
            continue
        val = _strip_yaml_scalar(val_raw)
        if val:
            yield section, key, val


def _extract_cli_flags(text: str, lossy_flags: list, notes: list, exact_hints: set):
    """Scan CLI flags inside TOML arrays like `engine_args = [...]` or `tail_args = [...]`."""
    low = text.lower()
    if "--fn-ar-exact" in low or "--ar-exact" in low:
        exact_hints.add("ar_exact")
        notes.append("cli: exact all-reduce enabled")
    for m in re.finditer(r"--kv(?:-cache)?-dtype[=\s\"']+([a-z0-9_.-]+)", low):
        dv = m.group(1)
        if dv not in _FULL_PREC_VALS and _LOSSY_TOKEN_RE.search(dv):
            lossy_flags.append(f"--kv-dtype: {dv}")
    for m in re.finditer(r"--fn-hc-backend[=\s\"']+([a-z0-9_.-]+)", low):
        hv = m.group(1)
        if hv not in _FULL_PREC_VALS and _LOSSY_TOKEN_RE.search(hv):
            lossy_flags.append(f"--fn-hc-backend: {hv}")
    if re.search(r"--gdn[-_]fp16\b", low):
        lossy_flags.append("--gdn-fp16: enabled")


def _check_kv_entry(section, key, val, lossy_flags, notes, exact_hints, plugins, model_hints, quant_hints):
    """Classify one normalized YAML/TOML (section, key, val) entry."""
    val_low = val.lower()
    in_hc = any(s in ("hyper_connection", "hyper_connections", "hc", "mhc") for s in section)
    in_ar = any(s in ("all_reduce", "allreduce", "tp_all_reduce") for s in section)
    in_plugin = "plugin_options" in section
    in_plugins_tbl = section == ("plugins",)
    in_model_tbl = section in (("model",), ("models",)) or (len(section) >= 1 and section[0] == "models")
    is_dtype_hint = (
        key in _DTYPE_HINT_KEYS
        or (in_hc and key in ("quant", "dtype", "wire", "mode"))
        or (in_ar and key in ("wire", "mode", "dtype", "quant"))
    )
    label = ".".join((*section[-1:], key)) if (in_hc or in_ar or in_plugin) else key

    # Collect model & quantization auto-detection hints for both Radiance and Saber.
    if in_plugins_tbl and key == "name":
        plugins.add(val_low)
    if key in ("model", "path") and (in_model_tbl or not section):
        model_hints.append(val)
        quant_hints.append(val)
    elif key in ("served_id", "name", "repo") and (section == ("model",) or in_model_tbl):
        model_hints.append(val)
        quant_hints.append(val)
    elif key == "tier_id":
        quant_hints.insert(0, val)
        model_hints.append(val)
    elif key == "xen_model":
        model_hints.insert(0, val)
        quant_hints.insert(0, val)
    elif key == "xen_served_name":
        if val_low != "xenithium":
            model_hints.append(val)
            quant_hints.append(val)
    elif key == "xen_model_env":
        if val_low != "auto":
            model_hints.append(val)
            quant_hints.append(val)
    elif key in _WEIGHT_DTYPE_KEYS:
        quant_hints.insert(0, val)

    # Lossy / lossless classification
    if key in _KV_LOSSY_KEYS:
        if val_low not in _FULL_PREC_VALS and _LOSSY_TOKEN_RE.search(val_low):
            lossy_flags.append(f"{label}: {val}")
        elif val_low not in _FULL_PREC_VALS:
            notes.append(f"{label}: {val}")
    elif key in _STATE_DTYPE_KEYS or key in ("gdn_state", "gdn_state_dtype"):
        if val_low not in _F32_ONLY_VALS:
            lossy_flags.append(f"{label}: {val}")
    elif key in _CHECKPOINT_DTYPE_KEYS:
        if val_low not in _F32_ONLY_VALS:
            if _LOSSY_TOKEN_RE.search(val_low):
                lossy_flags.append(f"{label}: {val}")
            else:
                notes.append(f"{label}: {val} (snapshots only)")
    elif key in _WIRE_KEYS or (in_ar and key in ("wire", "mode", "dtype", "quant")) or (in_hc and key == "wire"):
        if val_low in ("exact", "bf16", "fp16", "f16", "fp32", "f32"):
            exact_hints.add("ar_exact")
        elif val_low not in _FULL_PREC_VALS and _LOSSY_TOKEN_RE.search(val_low):
            lossy_flags.append(f"{label}: {val}")
        elif val_low not in _FULL_PREC_VALS:
            notes.append(f"{label}: {val}")
    elif key in _SABER_P2P_KEYS:
        if val_low == "band":
            lossy_flags.append(f"{label}: band (permits WHT6)")
        elif val_low in ("exact", "sdma"):
            exact_hints.add("ar_exact")
            is_dtype_hint = True
            notes.append(f"{label}: {val}")
    elif key in _SABER_EXACT_KEYS:
        is_dtype_hint = True
        if val_low in _TRUE_VALS:
            exact_hints.add("ar_exact")
        elif val_low in _FALSE_VALS:
            lossy_flags.append(f"{label}: {val}")
    elif key in _SABER_HC_BACKEND_KEYS:
        is_dtype_hint = True
        if val_low not in _FULL_PREC_VALS and _LOSSY_TOKEN_RE.search(val_low):
            lossy_flags.append(f"{label}: {val}")
    elif key in _SABER_LOSSY_BOOL_KEYS:
        is_dtype_hint = True
        if val_low in _TRUE_VALS:
            lossy_flags.append(f"{label}: {val}")
    elif key == "xen_kv":
        is_dtype_hint = True
        if val_low in ("int8", "int8-v4"):
            lossy_flags.append(f"{label}: {val}")
    elif key == "xen_wire":
        is_dtype_hint = True
        if val_low == "int8":
            lossy_flags.append(f"{label}: int8")
        elif val_low == "fp32":
            exact_hints.add("ar_exact")
        elif val_low == "bf16":
            notes.append(f"{label}: bf16 (exact sums require fp32)")
    elif key == "xen_prefill_wire":
        is_dtype_hint = True
        if val_low == "fp32":
            exact_hints.add("ar_exact")
        elif val_low in ("bf16", "auto"):
            notes.append(f"{label}: {val}")
    elif key == "xen_gdn_w4":
        is_dtype_hint = True
        if val_low in ("int4", "int4-qkvz"):
            lossy_flags.append(f"{label}: {val}")
        elif val_low == "int8":
            notes.append(f"{label}: int8 (qwen38 default baseline)")
    elif key == "xen_decode_w4":
        is_dtype_hint = True
        if val_low == "a8":
            lossy_flags.append(f"{label}: a8")
        elif val_low == "exact":
            exact_hints.add("ar_exact")
    elif key == "xen_prefill_w4":
        is_dtype_hint = True
        if val_low == "a8":
            lossy_flags.append(f"{label}: a8")
        elif val_low == "exact":
            exact_hints.add("ar_exact")
        elif val_low == "dequant":
            notes.append(f"{label}: dequant (bf16 activations)")
    elif key == "xen_prefill_moe":
        is_dtype_hint = True
        if val_low in ("w4a8", "w4a16-fast"):
            lossy_flags.append(f"{label}: {val}")
        elif val_low == "auto":
            notes.append(f"{label}: auto (w4a8 on 4 cards / Qwen4 1 card, else w4a16)")
    elif key == "xen_decode_moe":
        is_dtype_hint = True
        if val_low == "w4a8":
            lossy_flags.append(f"{label}: w4a8")
        elif val_low == "auto":
            notes.append(f"{label}: auto (w4a8 if calibrated)")
    elif key == "xen_prefill_dense":
        is_dtype_hint = True
        if val_low in ("w8a8", "w8a8-row"):
            lossy_flags.append(f"{label}: {val}")
    elif key == "xen_lm_head":
        is_dtype_hint = True
        if val_low == "int4":
            lossy_flags.append(f"{label}: int4")
        elif val_low in ("int4-rescore", "int8", "auto"):
            notes.append(f"{label}: {val}")
    elif key in ("xen_decode_attn", "xen_prefill_attn"):
        is_dtype_hint = True
        if val_low in ("int8", "int8-fast"):
            lossy_flags.append(f"{label}: {val}")
        elif val_low == "exact":
            exact_hints.add("ar_exact")
        elif val_low in ("fast", "auto", "onednn"):
            notes.append(f"{label}: {val}")
    elif key == "xen_qsa_prefill":
        is_dtype_hint = True
        if val_low == "xmx":
            lossy_flags.append(f"{label}: xmx (integer XMX over stored KV codes)")
        elif val_low == "auto":
            notes.append(f"{label}: auto (uses xmx where supported, else simd)")
    elif key in ("xen_attn_select", "xen_prefill_select"):
        try:
            if int(val_low) > 0:
                is_dtype_hint = True
                lossy_flags.append(f"{label}: {val} (sparse page selection)")
            else:
                is_dtype_hint = True
        except ValueError:
            pass
    elif key == "xen_trained_qsa_delta_dir":
        is_dtype_hint = True
        lossy_flags.append(f"{label}: enabled (trained sparse page selection)")
    elif key == "xen_trained_qsa_prefill_xmx":
        if val_low in _TRUE_VALS:
            is_dtype_hint = True
            lossy_flags.append(f"{label}: {val} (selective prompt reading)")
    elif key == "xen_tp_split":
        if val_low != "even":
            notes.append(f"{label}: {val} (summation order changes)")
    elif key == "xen_prefill_short":
        try:
            if int(val_low) > 0:
                notes.append(f"{label}: {val} (short calls use decode kernels)")
        except ValueError:
            pass
    elif key in _HC_QUANT_KEYS or (in_hc and key in ("quant", "quantization", "dtype", "mode")):
        if val_low in _TRUE_VALS or (val_low not in _FULL_PREC_VALS and _LOSSY_TOKEN_RE.search(val_low)):
            lossy_flags.append(f"{label}: {val}")
        elif val_low not in _FULL_PREC_VALS and val_low not in _FALSE_VALS:
            notes.append(f"{label}: {val}")
    elif key == "int8_verify":
        if val_low in _TRUE_VALS:
            lossy_flags.append(f"{label}: {val}")
        elif val_low == "auto":
            notes.append(f"{label}: auto (may quantize verify pass)")
    elif key in _WEIGHT_DTYPE_KEYS:
        if val_low not in _FULL_PREC_VALS and _LOSSY_TOKEN_RE.search(val_low):
            lossy_flags.append(f"{label}: {val}")
    elif key in _LOSSY_BOOL_TRUE_KEYS:
        if val_low in _TRUE_VALS:
            lossy_flags.append(f"{label}: {val}")
    elif key in _LOSSLESS_BOOL_KEYS:
        if val_low in _FALSE_VALS:
            lossy_flags.append(f"{label}: {val}")
    elif key in ("sparsity", "pruning", "prune_ratio"):
        try:
            if float(val_low) > 0:
                lossy_flags.append(f"{label}: {val}")
        except ValueError:
            pass
    elif in_plugin and _LOSSY_TOKEN_RE.search(val_low) and val_low not in _FULL_PREC_VALS:
        lossy_flags.append(f"{label}: {val}")
    elif key in _NOTE_KEYS or key in _SABER_NOTE_KEYS or key in _XEN_NOTE_KEYS:
        if val_low not in ("none", "null", "false", "0", "off", ""):
            notes.append(f"{label}: {val}")
        elif key in ("hc_write_read", "radiance_hc_write_read"):
            notes.append(f"{label}: {val}")
    return is_dtype_hint


def analyze_engine_config(config_text: str, filename: str | None = None) -> dict:
    """Stdlib-only lossless check + model/quant auto-detection for Radiance (YAML), Saber (TOML/YAML) & Xenithium (.env)."""
    digest = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    engine = detect_engine(config_text, filename)
    ext = Path(filename).suffix.lower() if filename else ""
    is_env = ext == ".env" or engine == "xenithium"
    is_toml = not is_env and (
        ext == ".toml" or (
            engine == "saber" and "=" in config_text and ("[[" in config_text or "[model]" in config_text.lower())
        )
    )
    if is_env:
        entries = list(_parse_env_kv(config_text))
    elif is_toml:
        entries = list(_parse_toml_kv(config_text))
    else:
        entries = list(_iter_yaml_kv(config_text))
    # Also scan YAML-style env/inline keys if mixed.
    lossy_flags = []
    notes = []
    exact_hints = set()
    plugins = set()
    model_hints = []
    quant_hints = []
    sampling = {}
    inferred_effort = None
    saw_effort_map = False
    saw_precision_hint = False
    for section, key, val in entries:
        if _check_kv_entry(section, key, val, lossy_flags, notes, exact_hints, plugins, model_hints, quant_hints):
            saw_precision_hint = True
        k_norm = str(key).strip().lower().replace("-", "_")
        v_str = str(val).strip()
        if k_norm in ("reasoning_effort", "default_reasoning_effort", "thinking_level", "think_level"):
            eff = normalize_reasoning_effort(v_str)
            if eff:
                inferred_effort = eff
        elif k_norm in ("enable_thinking", "think", "thinking") and inferred_effort is None:
            vl = v_str.lower()
            if vl in _FALSE_VALS:
                inferred_effort = "off"
            elif vl in _TRUE_VALS:
                inferred_effort = "on"
            else:
                eff = normalize_reasoning_effort(v_str)
                if eff:
                    inferred_effort = eff
        elif k_norm == "reasoning_effort_map":
            saw_effort_map = True
            notes.append(f"reasoning-effort-map: {v_str[:80]}")
        elif k_norm in ("temp", "temperature", "top_p", "top_k", "min_p"):
            canon_k = "temperature" if k_norm == "temp" else k_norm
            try:
                num = float(v_str)
                if math.isfinite(num):
                    sampling[canon_k] = int(num) if (canon_k == "top_k" and num.is_integer()) else round(num, 4)
            except ValueError:
                pass
    _extract_cli_flags(config_text, lossy_flags, notes, exact_hints)
    if saw_effort_map and not inferred_effort:
        notes.append("reasoning effort: template default (no explicit default in config)")
    # Saber-specific check: shipping saber_ar_wht without exact P2P/all-reduce override permits WHT6 >=128 KiB.
    if "saber_ar_wht" in plugins and "ar_exact" not in exact_hints:
        lossy_flags.append("plugins: saber_ar_wht (without exact/sdma override)")
        saw_precision_hint = True
    if "saber_ar_exact" in plugins and "saber_ar_wht" not in plugins:
        saw_precision_hint = True

    inferred_quant = detect_quantization(*quant_hints)
    inferred_model = next((_clean_model_name(m) for m in model_hints if _clean_model_name(m)), None)
    # Deduplicate preserving order
    lossy_flags = list(dict.fromkeys(lossy_flags))
    notes = list(dict.fromkeys(notes))
    status = "lossy" if lossy_flags else ("lossless" if (saw_precision_hint or "ar_exact" in exact_hints) else "unknown")
    return {
        "has_config": True,
        "engine": engine,
        "sha256": digest,
        "lines": len(config_text.splitlines()),
        "status": status,
        "flags": lossy_flags,
        "notes": notes,
        "inferred_model": inferred_model,
        "inferred_quantization": inferred_quant,
        "inferred_reasoning_effort": inferred_effort,
        "sampling": sampling,
    }


_EFFORT_CANON = {
    "none": "off", "off": "off", "disabled": "off", "disable": "off", "no": "off",
    "false": "off", "0": "off", "thinking off": "off", "think off": "off", "no-think": "off",
    "minimal": "minimal", "min": "minimal",
    "low": "low",
    "medium": "medium", "med": "medium",
    "high": "high",
    "xhigh": "xhigh", "extra-high": "xhigh", "extra_high": "xhigh", "extra high": "xhigh",
    "max": "max", "maximum": "max",
    "on": "on", "enabled": "on", "enable": "on", "true": "on", "thinking on": "on", "think on": "on",
    "default": "default", "template-default": "default", "auto": "default",
}


def normalize_reasoning_effort(raw) -> str | None:
    """Normalize a thinking / reasoning-effort setting to a concise canonical label."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "on" if raw else "off"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if raw == 0:
            return "off"
        return f"budget={int(raw)}" if float(raw).is_integer() else f"budget={raw}"
    s = re.sub(r"\s+", " ", str(raw).strip())
    if not s:
        return None
    low = s.lower()
    if low in _EFFORT_CANON:
        return _EFFORT_CANON[low]
    return s[:48]


def _effort_from_extra(extra) -> str | None:
    if not isinstance(extra, dict):
        return None
    for k in ("reasoning_effort", "thinking_level", "think_level", "effort", "reasoning"):
        v = extra.get(k)
        if isinstance(v, dict):
            v = v.get("effort") or v.get("level") or v.get("budget_tokens") or v.get("type")
        eff = normalize_reasoning_effort(v)
        if eff:
            return eff
    for k in ("think", "enable_thinking", "thinking"):
        v = extra.get(k)
        if isinstance(v, dict):
            t = str(v.get("type") or "").lower()
            if t in ("disabled", "off", "none"):
                return "off"
            if v.get("budget_tokens") is not None:
                return f"budget={v['budget_tokens']}"
            if t in ("enabled", "adaptive"):
                return "on" if t == "enabled" else "adaptive"
        else:
            eff = normalize_reasoning_effort(v)
            if eff:
                return eff
    ctk = extra.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        for k in ("reasoning_effort", "thinking_level", "enable_thinking", "thinking"):
            if k in ctk:
                eff = normalize_reasoning_effort(ctk[k])
                if eff:
                    return eff
    return None


def infer_reasoning_effort(*, explicit=None, extra=None, cfg_info=None,
                           model=None, quantization=None, label=None, notes=None) -> str | None:
    """Resolve thinking / reasoning_effort from explicit field, API extra, engine config, or metadata."""
    eff = normalize_reasoning_effort(explicit)
    if eff:
        return eff
    eff = _effort_from_extra(extra)
    if eff:
        return eff
    if isinstance(cfg_info, dict) and cfg_info.get("inferred_reasoning_effort"):
        eff = normalize_reasoning_effort(cfg_info.get("inferred_reasoning_effort"))
        if eff:
            return eff
    # Notes explicit key=value (e.g. `reasoning_effort=max`, `reasoning_effort: high`, `thinking=off`)
    notes_s = str(notes or "")
    m = re.search(r"\b(?:reasoning[_ -]?effort|thinking[_ -]?level|think)\s*[:=]\s*([A-Za-z0-9_.-]+)", notes_s, flags=re.I)
    if m:
        eff = normalize_reasoning_effort(m.group(1))
        if eff:
            return eff
    if re.search(r"\bthinking\s+off\b|\bno[- ]thinking\b", notes_s, flags=re.I):
        return "off"
    # Model parentheticals: `Gemini Helium (Medium)`, `DeepSeek-V4.1 (Thinking OFF)`, `DeepSeek (Max)`
    model_s = str(model or "")
    m = re.search(r"\((XHigh|High|Medium|Low|Minimal|Max|Thinking\s+(?:ON|OFF))\)", model_s, flags=re.I)
    if m:
        return normalize_reasoning_effort(m.group(1))
    # Quantization / label hints (e.g. `stock xhigh`, `-max-5x`, `-thinking-off`)
    q_s = str(quantization or "")
    m = re.search(r"\b(XHigh|High|Medium|Low|Minimal)\b", q_s, flags=re.I)
    if m:
        return normalize_reasoning_effort(m.group(1))
    lbl_s = str(label or "")
    m = re.search(
        r"(?:^|[-_])(xhigh|high|medium|low|minimal|thinking-off|thinking-on|"
        r"max(?![-_](?:model|len|tok|ctx|num|seq|lanes|batch)))(?:[-_]|$|\d)",
        lbl_s, flags=re.I,
    )
    if m:
        return normalize_reasoning_effort(m.group(1).replace("-", " "))
    return None


def extract_sampling(*, cfg=None, cfg_info=None, notes=None) -> dict:
    """Collect compact sampling parameters (temperature, top_p, top_k, min_p) from run config / YAML / notes."""
    out = {}
    if isinstance(cfg_info, dict) and isinstance(cfg_info.get("sampling"), dict):
        out.update(cfg_info["sampling"])
    if isinstance(cfg, dict):
        if cfg.get("temperature") is not None and not isinstance(cfg.get("temperature"), bool):
            try:
                out["temperature"] = round(float(cfg["temperature"]), 4)
            except (TypeError, ValueError):
                pass
        extra = cfg.get("extra")
        if isinstance(extra, dict):
            for k in ("temperature", "top_p", "top_k", "min_p"):
                v = extra.get(k)
                if v is not None and not isinstance(v, bool):
                    try:
                        num = float(v)
                        if math.isfinite(num):
                            out[k] = int(num) if (k == "top_k" and num.is_integer()) else round(num, 4)
                    except (TypeError, ValueError):
                        pass
    if not out and notes:
        ns = str(notes)
        for rx, key in (
            (r"\btemp(?:erature)?\s*[:= ]\s*([0-9]+(?:\.[0-9]+)?)", "temperature"),
            (r"\btop[_-]?p\s*[:= ]\s*([0-9]+(?:\.[0-9]+)?)", "top_p"),
            (r"\btop[_-]?k\s*[:= ]\s*([0-9]+)\b", "top_k"),
        ):
            m = re.search(rx, ns, flags=re.I)
            if m:
                num = float(m.group(1))
                out[key] = int(num) if (key == "top_k" and num.is_integer()) else round(num, 4)
    return out


def _effort_display(eff: str | None) -> str | None:
    if not eff:
        return None
    disp_map = {
        "off": "Off", "minimal": "Minimal", "low": "Low", "medium": "Medium",
        "high": "High", "xhigh": "XHigh", "max": "Max", "on": "On", "default": "Default",
    }
    return disp_map.get(str(eff).lower(), str(eff))


def _effort_pill_html(eff: str | None) -> str:
    lbl = _effort_display(eff)
    if not lbl or lbl == "Default":
        return ""
    cls = "effort-pill"
    low = lbl.lower()
    if low in ("max", "xhigh"):
        cls += " eff-hi"
    elif low == "off":
        cls += " eff-off"
    return f' <span class="{cls}" title="Thinking / Reasoning Effort: {escape(lbl)}">Think: {escape(lbl)}</span>'


def _fmt_cap_short(mt) -> str | None:
    if mt is None or isinstance(mt, bool):
        return None
    try:
        n = int(mt)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}k"
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}k"
    if n >= 1024:
        return f"{n / 1024:.1f}k"
    return str(n)


def _cap_pill_html(mt, cutoffs: int = 0) -> str:
    short = _fmt_cap_short(mt)
    if not short:
        return ""
    is_warn = (int(mt) < 131072) or (int(cutoffs or 0) > 0)
    cls = "cap-pill cap-warn" if is_warn else "cap-pill"
    cut_note = f"; {int(cutoffs)} cutoff(s)" if int(cutoffs or 0) > 0 else "; 0 cutoffs"
    tip = f"Per-turn output token cap active: {int(mt):,} tokens/turn{cut_note}"
    return f' <span class="{cls}" title="{escape(tip)}">Cap: {escape(short)}</span>'


def analyze_radiance_config(yaml_text: str) -> dict:
    """Backward-compatible wrapper around `analyze_engine_config`."""
    return analyze_engine_config(yaml_text, filename="radiance.yaml")


def _resolve_radiance_config(obj, origin, base_dir):
    """Validate optional inline/file engine config (Radiance YAML, Saber TOML, or Xenithium .env) and return (text, info)."""
    inline_key = "config" if "config" in obj and obj["config"] is not None else (
        "radiance_config" if "radiance_config" in obj and obj["radiance_config"] is not None else None
    )
    path_key = "config_path" if "config_path" in obj and obj["config_path"] is not None else (
        "radiance_config_path" if "radiance_config_path" in obj and obj["radiance_config_path"] is not None else None
    )
    if inline_key and path_key:
        raise ValueError(f"{origin}: provide either '{inline_key}' or '{path_key}', not both")
    if ("config" in obj and obj["config"] is not None) and ("radiance_config" in obj and obj["radiance_config"] is not None):
        raise ValueError(f"{origin}: provide either 'config' or 'radiance_config', not both")
    if ("config_path" in obj and obj["config_path"] is not None) and ("radiance_config_path" in obj and obj["radiance_config_path"] is not None):
        raise ValueError(f"{origin}: provide either 'config_path' or 'radiance_config_path', not both")

    config_text = None
    config_path = None
    if inline_key:
        config_text = obj[inline_key]
        if not isinstance(config_text, str) or not config_text.strip():
            raise ValueError(f"{origin}: '{inline_key}' must be a non-empty config string")
        if len(config_text.encode("utf-8")) > MAX_CONFIG_BYTES:
            raise ValueError(f"{origin}: '{inline_key}' exceeds {MAX_CONFIG_BYTES} bytes")
    elif path_key:
        rel = obj[path_key]
        if not isinstance(rel, str) or not rel.strip():
            raise ValueError(f"{origin}: '{path_key}' must be a non-empty relative path")
        p_rel = Path(rel)
        if p_rel.is_absolute() or ".." in p_rel.parts or not p_rel.parts or p_rel.parts[0] != "results":
            raise ValueError(f"{origin}: '{path_key}' must stay inside results/ (got {rel!r})")
        if p_rel.suffix.lower() not in (".yaml", ".yml", ".toml", ".env"):
            raise ValueError(f"{origin}: '{path_key}' must end with .yaml, .yml, .toml, or .env")
        root = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
        full = (root / p_rel).resolve()
        results_root = (root / "results").resolve()
        if results_root not in full.parents:
            raise ValueError(f"{origin}: '{path_key}' escapes results/")
        if not full.is_file():
            raise ValueError(f"{origin}: config file not found: {rel}")
        raw_bytes = full.read_bytes()
        if len(raw_bytes) > MAX_CONFIG_BYTES:
            raise ValueError(f"{origin}: config file exceeds {MAX_CONFIG_BYTES} bytes: {rel}")
        config_text = raw_bytes.decode("utf-8")
        if not config_text.strip():
            raise ValueError(f"{origin}: config file is empty: {rel}")
        config_path = rel

    if "lossless" in obj and obj["lossless"] is not None and not isinstance(obj["lossless"], bool):
        raise ValueError(f"{origin}: 'lossless' must be a boolean")

    expected_sha = obj.get("config_sha256") if obj.get("config_sha256") is not None else obj.get("radiance_config_sha256")
    if config_text is None:
        if expected_sha is not None:
            raise ValueError(f"{origin}: 'config_sha256'/'radiance_config_sha256' requires an attached config")
        return None, {
            "has_config": False,
            "engine": "unknown",
            "path": None,
            "sha256": None,
            "lines": 0,
            "status": "missing",
            "flags": [],
            "notes": [],
            "inferred_model": None,
            "inferred_quantization": None,
            "claimed_lossless": obj.get("lossless"),
        }

    info = analyze_engine_config(config_text, filename=config_path)
    info["path"] = config_path
    info["claimed_lossless"] = obj.get("lossless")
    if expected_sha is not None:
        if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise ValueError(f"{origin}: 'radiance_config_sha256' must be a 64-char lowercase hex SHA-256")
        if info["sha256"] != expected_sha:
            raise ValueError(
                f"{origin}: 'radiance_config_sha256' mismatch (expected {expected_sha}, got {info['sha256']})"
            )
    if obj.get("lossless") is True and info["status"] == "lossy":
        raise ValueError(
            f"{origin}: 'lossless' is true but {info['engine']} config has lossy flags: {', '.join(info['flags'])}"
        )
    # Surface quant mismatch between JSON and detected config metadata as a transparent note.
    j_q = obj.get("quantization")
    if j_q and str(j_q).strip().lower() != "auto" and info["inferred_quantization"]:
        if str(j_q).strip().lower() != info["inferred_quantization"].lower():
            info["notes"].append(f"quant mismatch: json={j_q} vs config={info['inferred_quantization']}")
    return config_text, info


def validate_submission(obj, origin="<submission>", *, base_dir=None):
    """Validate one PR result JSON object. Raises ValueError with a clear message on error."""
    if not isinstance(obj, dict):
        raise ValueError(f"{origin}: submission must be a JSON object")
    for field in REQUIRED_FIELDS:
        if field not in obj:
            raise ValueError(f"{origin}: missing required field '{field}'")
    if obj["schema_version"] != 1:
        raise ValueError(f"{origin}: unsupported schema_version {obj['schema_version']!r} (expected 1)")
    for sfield in ("suite", "label", "backend", "hardware"):
        val = obj[sfield]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{origin}: '{sfield}' must be a non-empty string")
    _, cfg_info = _resolve_radiance_config(obj, origin, base_dir)
    for sfield, inferred_key in (("model", "inferred_model"), ("quantization", "inferred_quantization")):
        val = obj.get(sfield)
        is_missing_or_auto = val is None or (isinstance(val, str) and val.strip().lower() in ("", "auto"))
        if is_missing_or_auto:
            if not cfg_info.get(inferred_key):
                raise ValueError(
                    f"{origin}: '{sfield}' is required when it cannot be auto-detected from an attached config"
                )
        elif not isinstance(val, str) or not val.strip():
            raise ValueError(f"{origin}: '{sfield}' must be a non-empty string")
    mt = obj["max_tokens"]
    if mt is not None and (isinstance(mt, bool) or not isinstance(mt, int) or mt < 1):
        raise ValueError(f"{origin}: 'max_tokens' must be a positive integer or null (no cap)")
    re_eff = obj.get("reasoning_effort")
    if re_eff is not None:
        if not isinstance(re_eff, str) or not re_eff.strip() or len(re_eff.strip()) > 64:
            raise ValueError(f"{origin}: 'reasoning_effort' must be a non-empty string (<= 64 chars)")
    samp = obj.get("sampling")
    if samp is not None:
        if not isinstance(samp, dict):
            raise ValueError(f"{origin}: 'sampling' must be a JSON object")
        for sk, sv in samp.items():
            if not isinstance(sk, str) or not sk.strip():
                raise ValueError(f"{origin}: 'sampling' keys must be non-empty strings")
            if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                if not math.isfinite(sv):
                    raise ValueError(f"{origin}: 'sampling.{sk}' must be finite")
            elif sv is not None and not isinstance(sv, (str, bool)):
                raise ValueError(f"{origin}: 'sampling.{sk}' must be a number, string, or boolean")
    try:
        date.fromisoformat(str(obj["date"]))
    except ValueError as exc:
        raise ValueError(f"{origin}: 'date' must be YYYY-MM-DD") from exc

    ov = obj["overall"]
    if not isinstance(ov, dict):
        raise ValueError(f"{origin}: 'overall' must be an object")
    for field in REQUIRED_OVERALL:
        if field not in ov:
            raise ValueError(f"{origin}: missing 'overall.{field}'")
    n = ov["n"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"{origin}: 'overall.n' must be a positive integer")
    cutoffs = ov["cutoffs"]
    if isinstance(cutoffs, bool) or not isinstance(cutoffs, int) or not 0 <= cutoffs <= n:
        raise ValueError(f"{origin}: 'overall.cutoffs' must be an integer in [0, n]")
    for key, lo, hi in (("accuracy", 0.0, 1.0), ("overall_score", 0.0, 100.0),
                        ("token_efficiency_score", 0.0, 100.0)):
        val = ov[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not lo <= val <= hi:
            raise ValueError(f"{origin}: 'overall.{key}' must be a finite number in [{lo}, {hi}]")
    mtok = ov["mean_completion_tokens"]
    if isinstance(mtok, bool) or not isinstance(mtok, (int, float)) or not math.isfinite(mtok) or mtok < 0:
        raise ValueError(f"{origin}: 'overall.mean_completion_tokens' must be finite and >= 0")
    expected_eff = token_efficiency(ov["overall_score"], mtok)
    if abs(float(ov["token_efficiency_score"]) - expected_eff) > 0.15:
        raise ValueError(
            f"{origin}: 'overall.token_efficiency_score' ({ov['token_efficiency_score']}) does not match "
            f"formula result ({expected_eff}) from overall_score and mean_completion_tokens"
        )
    # Validate all optional numeric fields in `overall` so malformed submissions cannot crash HTML rendering.
    for opt_rate in ("completed_accuracy", "content_accuracy", "format_accuracy", "pair_accuracy", "test_pass_rate"):
        val = ov.get(opt_rate)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{origin}: 'overall.{opt_rate}' must be a finite number in [0.0, 1.0]")
    for opt_nonneg in ("mean_wall_s", "mean_kernel_speedup"):
        val = ov.get(opt_nonneg)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{origin}: 'overall.{opt_nonneg}' must be a finite number >= 0")
    for opt_cnt in ("loop_guards", "refusals"):
        val = ov.get(opt_cnt)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or not 0 <= val <= n:
                raise ValueError(f"{origin}: 'overall.{opt_cnt}' must be an integer in [0, n]")
    if ov.get("max_points") is not None:
        mp = ov["max_points"]
        if isinstance(mp, bool) or not isinstance(mp, int) or mp < 1:
            raise ValueError(f"{origin}: 'overall.max_points' must be a positive integer")
        tp = ov.get("total_points")
        if tp is not None:
            if isinstance(tp, bool) or not isinstance(tp, (int, float)) or not math.isfinite(tp) or not 0.0 <= tp <= mp + 1e-6:
                raise ValueError(f"{origin}: 'overall.total_points' must be in [0, max_points]")
    return obj


DEFAULT_REPO_URL = "https://github.com/Code000-211/microBenchmark"


def _slug_part(text, fallback="unknown"):
    """Convert free text into a safe lowercase filename segment."""
    s = re.sub(r"[^a-z0-9._-]+", "-", str(text or "").strip().lower()).strip("-._")
    return s or fallback


def submission_filename(entry):
    """Return canonical PR filename under results/ for a submission dict."""
    parts = (
        _slug_part(entry.get("submitter"), "community"),
        _slug_part(entry.get("model"), "model"),
        _slug_part(entry.get("quantization"), "quant"),
        _slug_part(entry.get("suite"), "suite"),
        _slug_part(entry.get("label"), "run"),
        _slug_part(entry.get("date"), date.today().isoformat()),
    )
    return "__".join(parts) + ".json"


def _compact_metrics_map(raw_map):
    out = {}
    for key, m in sorted((raw_map or {}).items()):
        if not isinstance(m, dict) or "n" not in m or "accuracy" not in m:
            continue
        item = {
            "n": int(m["n"]),
            "accuracy": round(float(m["accuracy"]), 6),
            "cutoffs": int(m.get("cutoffs", 0)),
        }
        if m.get("content_accuracy") is not None:
            item["content_accuracy"] = round(float(m["content_accuracy"]), 6)
        if m.get("format_accuracy") is not None:
            item["format_accuracy"] = round(float(m["format_accuracy"]), 6)
        if m.get("test_pass_rate") is not None:
            item["test_pass_rate"] = round(float(m["test_pass_rate"]), 6)
        if m.get("mean_kernel_speedup") is not None and not isinstance(m.get("mean_kernel_speedup"), bool):
            item["mean_kernel_speedup"] = round(float(m["mean_kernel_speedup"]), 3)
        if m.get("loop_guards") is not None:
            item["loop_guards"] = int(m["loop_guards"])
        if m.get("refusals") is not None:
            item["refusals"] = int(m["refusals"])
        if m.get("total_points") is not None and not isinstance(m.get("total_points"), bool):
            item["total_points"] = round(float(m["total_points"]), 1)
        if m.get("max_points") is not None and not isinstance(m.get("max_points"), bool):
            item["max_points"] = int(m["max_points"])
        if m.get("mean_points") is not None and not isinstance(m.get("mean_points"), bool):
            item["mean_points"] = round(float(m["mean_points"]), 2)
        out[str(key)] = item
    return out


def build_submission(rep_data, *, model=None, quantization=None, suite=None, backend=None,
                     hardware=None, label=None, submitter=None, notes=None, run_date=None,
                     reasoning_effort=None, config_text=None, config_filename=None, config_path=None,
                     lossless=None, base_dir=None, validate=True):
    """Build a schema_version=1 PR submission dict from a `report()` result."""
    cfg = rep_data.get("config") or {}
    ov = rep_data.get("overall") or {}
    cfg_info = None
    if config_text is not None:
        cfg_info = analyze_engine_config(config_text, filename=config_path or config_filename)

    resolved_model = model or (cfg_info or {}).get("inferred_model") or cfg.get("model")
    resolved_quant = quantization or (cfg_info or {}).get("inferred_quantization")
    det_engine = (cfg_info or {}).get("engine")
    resolved_backend = backend or (det_engine if det_engine not in (None, "unknown") else None)
    resolved_label = label or cfg.get("label") or "run"
    resolved_date = str(run_date or date.today().isoformat())

    mean_tok = ov.get("mean_completion_tokens")
    if mean_tok is None:
        n_val = int(ov["n"])
        mean_tok = float(ov.get("completion_tokens", 0)) / max(1, n_val)
    mean_tok = round(float(mean_tok), 2)
    overall_score = ov.get("overall_score")
    if overall_score is None:
        overall_score = round(100.0 * float(ov["accuracy"]), 2)
    overall_score = round(float(overall_score), 2)
    eff_score = ov.get("token_efficiency_score")
    if eff_score is None:
        eff_score = token_efficiency(overall_score, mean_tok)
    eff_score = round(float(eff_score), 2)

    overall = {
        "n": int(ov["n"]),
        "accuracy": round(float(ov["accuracy"]), 6),
        "overall_score": overall_score,
        "token_efficiency_score": eff_score,
        "mean_completion_tokens": mean_tok,
        "cutoffs": int(ov.get("cutoffs", 0)),
    }
    for opt_k in ("completed_accuracy", "content_accuracy", "format_accuracy", "pair_accuracy", "test_pass_rate", "mean_wall_s", "mean_kernel_speedup"):
        if ov.get(opt_k) is not None and not isinstance(ov.get(opt_k), bool):
            overall[opt_k] = round(float(ov[opt_k]), 6 if opt_k.endswith(("accuracy", "_rate")) else 3)
    if ov.get("loop_guards") is not None and not isinstance(ov.get("loop_guards"), bool):
        overall["loop_guards"] = int(ov["loop_guards"])
    if ov.get("refusals") is not None and not isinstance(ov.get("refusals"), bool):
        overall["refusals"] = int(ov["refusals"])
    if ov.get("scoring_mode") == "points" or ov.get("max_points") is not None:
        overall["scoring_mode"] = "points"
        if ov.get("max_points") is not None:
            overall["max_points"] = int(ov["max_points"])
        if ov.get("total_points") is not None:
            overall["total_points"] = round(float(ov["total_points"]), 1)
        if ov.get("mean_points") is not None:
            overall["mean_points"] = round(float(ov["mean_points"]), 2)

    max_tokens = None if cfg.get("no_cap") else cfg.get("max_tokens")
    is_v5_sub = (
        str(suite or "").strip().lower() in ("v5", "v5-cal")
        or overall.get("scoring_mode") == "points"
        or overall.get("max_points") is not None
    )
    entry = {
        "schema_version": 1,
        "suite_version": CURRENT_SUITE_VERSION if is_v5_sub else LIVE_V4_VERSION,
        "model": resolved_model or "",
        "quantization": resolved_quant or "",
        "suite": suite or "",
        "max_tokens": max_tokens,
        "label": str(resolved_label),
        "backend": resolved_backend or "",
        "hardware": hardware or "",
        "date": resolved_date,
        "overall": overall,
    }
    if submitter:
        entry["submitter"] = str(submitter).strip()
    resolved_effort = infer_reasoning_effort(
        explicit=reasoning_effort,
        extra=cfg.get("extra"),
        cfg_info=cfg_info,
        model=resolved_model,
        quantization=resolved_quant,
        label=resolved_label,
        notes=notes,
    )
    if resolved_effort:
        entry["reasoning_effort"] = resolved_effort
    resolved_sampling = extract_sampling(cfg=cfg, cfg_info=cfg_info, notes=notes)
    if resolved_sampling:
        entry["sampling"] = resolved_sampling
    if notes:
        entry["notes"] = str(notes).strip()
    if lossless is not None:
        entry["lossless"] = bool(lossless)
    if config_path:
        entry["config_path"] = str(config_path)
        if cfg_info is not None:
            entry["config_sha256"] = cfg_info["sha256"]
    elif config_text is not None:
        entry["config"] = config_text
        entry["config_sha256"] = cfg_info["sha256"]

    tiers = _compact_metrics_map(rep_data.get("tiers"))
    if tiers:
        entry["tiers"] = tiers
    langs = _compact_metrics_map(rep_data.get("languages"))
    if langs:
        entry["languages"] = langs
    cats = _compact_metrics_map(rep_data.get("categories"))
    if cats:
        entry["categories"] = cats
    doms = _compact_metrics_map(rep_data.get("domains"))
    if doms:
        entry["domains"] = doms

    if validate:
        if config_path and config_text is None:
            validate_submission(entry, origin="<submission>", base_dir=base_dir)
        elif config_path and config_text is not None:
            # Validate metadata & inline config text without requiring the repo file path to exist yet.
            tmp = dict(entry)
            tmp.pop("config_path", None)
            tmp["config"] = config_text
            validate_submission(tmp, origin="<submission>", base_dir=base_dir)
        else:
            validate_submission(entry, origin="<submission>", base_dir=base_dir)
    return entry


CURRENT_SUITE_VERSION = "v5.0"
LIVE_V4_VERSION = "v4.0"
LEGACY_V40_VERSION = "v4.0-legacy"
LEGACY_V32_VERSION = "v3.2-legacy"
LEGACY_V31_VERSION = "v3.1-legacy"
LEGACY_V3_VERSION = "v3-legacy"
LEGACY_V2_VERSION = "v2-legacy"
LEGACY_SUITE_VERSION = "v1-legacy"


def is_v5_entry(entry) -> bool:
    """Return True if a submission belongs to the continuous-quality v5 optimization track."""
    ov = entry.get("overall") or {}
    st = str(entry.get("suite") or "").strip().lower()
    sv = str(entry.get("suite_version") or "").strip().lower()
    return (
        ov.get("scoring_mode") == "points"
        or ov.get("max_points") is not None
        or st in ("v5", "v5-cal")
        or sv.startswith("v5")
    )


def load_results(results_dir, *, default_version=None, base_dir=None):
    """Load and validate every *.json submission in results_dir."""
    root = Path(results_dir)
    if not root.exists():
        return []
    resolved_base = Path(base_dir).resolve() if base_dir is not None else root.resolve().parent
    entries = []
    for path in sorted(root.glob("*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        validate_submission(obj, origin=str(path), base_dir=resolved_base)
        cfg_text, cfg_info = _resolve_radiance_config(obj, str(path), resolved_base)
        entry = dict(obj)
        if not entry.get("suite_version"):
            if default_version is not None:
                entry["suite_version"] = default_version
            else:
                entry["suite_version"] = CURRENT_SUITE_VERSION if is_v5_entry(entry) else LIVE_V4_VERSION
        for sfield, inferred_key in (("model", "inferred_model"), ("quantization", "inferred_quantization")):
            cur = entry.get(sfield)
            if cur is None or (isinstance(cur, str) and cur.strip().lower() in ("", "auto")):
                entry[sfield] = cfg_info[inferred_key]
        entry["_file"] = path.name
        entry["_config_info"] = cfg_info
        if cfg_text is not None:
            entry["_config_yaml"] = cfg_text
        entries.append(entry)
    return entries


def load_legacy_v40_results(results_dir):
    """Load and validate archived 64-task v4.0 submissions from results/legacy-v4.0/."""
    root = Path(results_dir)
    v40_dir = root / "legacy-v4.0"
    if not v40_dir.exists():
        return []
    return load_results(v40_dir, default_version=LEGACY_V40_VERSION, base_dir=root.resolve().parent)


def load_legacy_v32_results(results_dir):
    """Load and validate archived 64-task v3.2 submissions from results/legacy-v3.2/."""
    root = Path(results_dir)
    v32_dir = root / "legacy-v3.2"
    if not v32_dir.exists():
        return []
    return load_results(v32_dir, default_version=LEGACY_V32_VERSION, base_dir=root.resolve().parent)


def load_legacy_v31_results(results_dir):
    """Load and validate archived 100-task v3.1 submissions from results/legacy-v3.1/."""
    root = Path(results_dir)
    v31_dir = root / "legacy-v3.1"
    if not v31_dir.exists():
        return []
    return load_results(v31_dir, default_version=LEGACY_V31_VERSION, base_dir=root.resolve().parent)


def load_legacy_v3_results(results_dir):
    """Load and validate archived 100-task v3.0 submissions from results/legacy-v3/."""
    root = Path(results_dir)
    v3_dir = root / "legacy-v3"
    if not v3_dir.exists():
        return []
    return load_results(v3_dir, default_version=LEGACY_V3_VERSION, base_dir=root.resolve().parent)


def load_legacy_v2_results(results_dir):
    """Load and validate archived 64-task v2 submissions from results/legacy-v2/."""
    root = Path(results_dir)
    v2_dir = root / "legacy-v2"
    if not v2_dir.exists():
        return []
    return load_results(v2_dir, default_version=LEGACY_V2_VERSION, base_dir=root.resolve().parent)


def load_legacy_v1_results(results_dir):
    """Load and validate archived 52-task v1 submissions from results/legacy/."""
    root = Path(results_dir)
    v1_dir = root / "legacy"
    if not v1_dir.exists():
        return []
    return load_results(v1_dir, default_version=LEGACY_SUITE_VERSION, base_dir=root.resolve().parent)


def load_legacy_results(results_dir):
    """Load and validate archived submissions from results/legacy-v4.0/, results/legacy-v3.2/, results/legacy-v3.1/, results/legacy-v3/, results/legacy-v2/, and results/legacy/."""
    return (
        load_legacy_v40_results(results_dir)
        + load_legacy_v32_results(results_dir)
        + load_legacy_v31_results(results_dir)
        + load_legacy_v3_results(results_dir)
        + load_legacy_v2_results(results_dir)
        + load_legacy_v1_results(results_dir)
    )


_OPENCAST_RE = re.compile(r"\bopen\s*cast(?:\s*[-_ ]?(v\d+(?:\.\d+)*[a-z0-9]*))?\b", re.IGNORECASE)


def _parse_opencast_meta(entry):
    """Detect OpenCAST control-vector runs and split clean base quant + version badge."""
    q = str(entry.get("quantization") or "")
    lbl = str(entry.get("label") or "")
    m = _OPENCAST_RE.search(q) or _OPENCAST_RE.search(lbl)
    if not m:
        return {"is_oc": False, "tag": "", "base_quant": q}
    ver = m.group(1)
    tag = f"OpenCAST {ver}" if ver else "OpenCAST"
    base_q = _OPENCAST_RE.sub("", q).strip(" -·/|+")
    base_q = re.sub(r"\s{2,}", " ", base_q).strip() or q
    return {"is_oc": True, "tag": tag, "base_quant": base_q}


def _compute_opencast_metas(ranked):
    """Return per-entry OpenCAST metadata including automatic matched-Stock score/token deltas."""
    metas = [_parse_opencast_meta(e) for e in ranked]
    stock_by_key = {}
    for e, m in zip(ranked, metas):
        if m["is_oc"]:
            continue
        key = (
            str(e.get("suite") or "").lower(),
            str(e.get("suite_version") or CURRENT_SUITE_VERSION).lower(),
            str(e.get("model") or "").strip().lower(),
            re.sub(r"[\s_-]+", "", m["base_quant"].lower()),
        )
        prev = stock_by_key.get(key)
        if prev is None or e["overall"]["overall_score"] > prev["overall"]["overall_score"]:
            stock_by_key[key] = e
    for e, m in zip(ranked, metas):
        m["score_delta"] = None
        m["tok_pct"] = None
        m["base_score"] = None
        if not m["is_oc"]:
            continue
        key = (
            str(e.get("suite") or "").lower(),
            str(e.get("suite_version") or CURRENT_SUITE_VERSION).lower(),
            str(e.get("model") or "").strip().lower(),
            re.sub(r"[\s_-]+", "", m["base_quant"].lower()),
        )
        base = stock_by_key.get(key)
        if base is not None:
            b_sc = float(base["overall"]["overall_score"])
            b_tk = float(base["overall"]["mean_completion_tokens"])
            m["score_delta"] = round(float(e["overall"]["overall_score"]) - b_sc, 2)
            m["base_score"] = round(b_sc, 2)
            if b_tk > 0:
                m["tok_pct"] = round(100.0 * (float(e["overall"]["mean_completion_tokens"]) - b_tk) / b_tk, 1)
    return metas


def _fmt_tok_short(v):
    v = float(v)
    return f"{v / 1000.0:.1f}k" if v >= 1000.0 else f"{v:.0f}"


def compute_pareto_flags(entries):
    """Compute Pareto optimality separately within each (suite, suite_version) (apples-to-apples!)."""
    by_suite = {}
    for idx, e in enumerate(entries):
        key = (e["suite"], e.get("suite_version") or CURRENT_SUITE_VERSION)
        by_suite.setdefault(key, []).append(idx)
    flags = [False] * len(entries)
    for idxs in by_suite.values():
        for i in idxs:
            si = entries[i]["overall"]["overall_score"]
            ti = entries[i]["overall"]["mean_completion_tokens"]
            dominated = any(
                pareto_relation(si, ti,
                                entries[j]["overall"]["overall_score"],
                                entries[j]["overall"]["mean_completion_tokens"]) == "dominates"
                for j in idxs if j != i
            )
            flags[i] = not dominated
    return flags


def _nice_range(lo, hi, *, hard_min=0.0, hard_max=None, pad_frac=0.14, min_span=1.0, ticks=5):
    """Compute human-friendly zoomed axis bounds and evenly spaced tick values."""
    lo, hi = float(lo), float(hi)
    span = hi - lo
    if span < min_span:
        mid = (lo + hi) / 2.0
        lo = mid - min_span / 2.0
        hi = mid + min_span / 2.0
        span = min_span
    pad = span * pad_frac
    lo -= pad
    hi += pad
    if hard_min is not None:
        lo = max(hard_min, lo)
    if hard_max is not None:
        hi = min(hard_max, hi)
    if hi - lo < 1e-6:
        hi = lo + min_span
    raw_step = (hi - lo) / max(1, ticks - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step)) if raw_step > 0 else 1.0
    norm = raw_step / mag
    step = (1 if norm <= 1 else (2 if norm <= 2 else (2.5 if norm <= 2.5 else (5 if norm <= 5 else 10)))) * mag
    tick_lo = math.floor(lo / step) * step
    tick_hi = math.ceil(hi / step) * step
    if hard_min is not None:
        tick_lo = max(hard_min, tick_lo)
    if hard_max is not None:
        tick_hi = min(hard_max, tick_hi)
    if tick_hi - tick_lo < step:
        tick_hi = tick_lo + step
    vals = []
    cur = tick_lo
    while cur <= tick_hi + step * 1e-6 and len(vals) < 12:
        vals.append(round(cur, 6))
        cur += step
    if hard_max is not None and vals and vals[-1] < hard_max and abs(hard_max - vals[-1]) < step * 0.15:
        vals[-1] = hard_max
    return tick_lo, tick_hi, vals


def _multi_pareto_svg(entries, flags):
    if not entries:
        return '<div class="empty">No benchmark submissions yet.</div>'
    w, h = 960, 400
    pad_l, pad_r, pad_t, pad_b = 64, 48, 34, 54
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    xs = [float(e["overall"]["mean_completion_tokens"]) for e in entries]
    ys = [float(e["overall"]["overall_score"]) for e in entries]
    min_x, max_x, x_ticks = _nice_range(min(xs), max(xs), hard_min=0.0, pad_frac=0.14, min_span=40.0, ticks=5)
    min_y, max_y, y_ticks = _nice_range(min(ys), max(ys), hard_min=0.0, hard_max=100.0, pad_frac=0.18, min_span=8.0, ticks=5)

    def sx(t):
        return pad_l + ((float(t) - min_x) / (max_x - min_x)) * plot_w

    def sy(s):
        return (h - pad_b) - ((float(s) - min_y) / (max_y - min_y)) * plot_h

    def fmt_tick(v):
        return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"

    grid = "".join(
        f'<line x1="{pad_l}" y1="{sy(yv):.1f}" x2="{w - pad_r}" y2="{sy(yv):.1f}" stroke="var(--border)" stroke-dasharray="3 4" stroke-width="1"/>'
        f'<text x="{pad_l - 10}" y="{sy(yv) + 4:.1f}" font-size="11.5" text-anchor="end" fill="var(--muted)">{fmt_tick(yv)}</text>'
        for yv in y_ticks
    )
    x_grid = "".join(
        f'<line x1="{sx(xv):.1f}" y1="{pad_t}" x2="{sx(xv):.1f}" y2="{h - pad_b}" stroke="var(--border)" stroke-dasharray="3 4" stroke-width="1" opacity="0.65"/>'
        f'<text x="{sx(xv):.1f}" y="{h - pad_b + 20:.1f}" font-size="11.5" text-anchor="middle" fill="var(--muted)">{fmt_tick(xv)}</text>'
        for xv in x_ticks
    )

    # Draw a bold step-frontier line (+ faint guide line & subtle area) strictly per suite.
    by_suite_front = {}
    for e, is_p in zip(entries, flags):
        if is_p:
            by_suite_front.setdefault(e["suite"], []).append(
                (sx(e["overall"]["mean_completion_tokens"]), sy(e["overall"]["overall_score"]))
            )
    suite_colors = ("var(--accent)", "var(--accent-2)", "#f59e0b", "#10b981", "#ec4899")
    suite_list = sorted(by_suite_front.keys())
    suite_color_map = {s: suite_colors[i % len(suite_colors)] for i, s in enumerate(suite_list)}
    front_paths = []
    for s_name, pts_list in by_suite_front.items():
        pts_list.sort(key=lambda item: (item[0], item[1]))
        col = suite_color_map[s_name]
        # Classic Pareto stairstep from left-bottom through optimal points to right edge
        step_pts = [(pts_list[0][0], h - pad_b), pts_list[0]]
        for (px, py) in pts_list[1:]:
            step_pts.append((px, step_pts[-1][1]))
            step_pts.append((px, py))
        step_pts.append((w - pad_r, step_pts[-1][1]))
        d_line = " ".join(f"{'M' if idx == 0 else 'L'}{x:.1f},{y:.1f}" for idx, (x, y) in enumerate(step_pts))
        front_paths.append(
            f'<path d="{d_line}" fill="none" stroke="{col}" stroke-width="2.6" stroke-linejoin="round" opacity="0.9"/>'
        )
        if len(pts_list) >= 2:
            d_diag = " ".join(f"{'M' if idx == 0 else 'L'}{x:.1f},{y:.1f}" for idx, (x, y) in enumerate(pts_list))
            front_paths.append(
                f'<path d="{d_diag}" fill="none" stroke="{col}" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.55"/>'
            )
        area_pts = list(step_pts) + [(w - pad_r, h - pad_b)]
        d_area = " ".join(f"{'M' if idx == 0 else 'L'}{x:.1f},{y:.1f}" for idx, (x, y) in enumerate(area_pts)) + " Z"
        front_paths.append(f'<path d="{d_area}" fill="{col}" opacity="0.06"/>')

    # Smart collision-free label placement for ALL points.
    placed = []
    oc_metas = _compute_opencast_metas(entries)
    for idx, (e, is_p, ocm) in enumerate(zip(entries, flags, oc_metas)):
        ov = e["overall"]
        x, y = sx(ov["mean_completion_tokens"]), sy(ov["overall_score"])
        short_model = e["model"] if len(e["model"]) <= 22 else e["model"][:21] + "…"
        lbl = f"⚡ {ocm['tag']} · {short_model}" if ocm["is_oc"] else f"{short_model} ({e['quantization']})"
        est_w = max(84.0, len(lbl) * 6.8 + 18.0)
        flip_left = (x + 14 + est_w) > (w - pad_r)
        lx = (x - 14) if flip_left else (x + 14)
        anchor = "end" if flip_left else "start"
        ly_init = (y - 13) if (is_p or ocm["is_oc"]) else (y + 4)
        placed.append({
            "idx": idx, "e": e, "is_p": is_p, "oc": ocm, "x": x, "y": y, "lx": lx, "ly": ly_init,
            "anchor": anchor, "lbl": lbl, "est_w": est_w,
        })
    # Sort top-to-bottom and nudge labels apart if they overlap horizontally and vertically.
    placed.sort(key=lambda p: (p["ly"], p["x"]))
    for i in range(len(placed)):
        a = placed[i]
        for j in range(i):
            b = placed[j]
            same_side = (a["anchor"] == b["anchor"] and abs(a["x"] - b["x"]) < max(a["est_w"], b["est_w"]) * 0.95)
            if same_side and abs(a["ly"] - b["ly"]) < 18:
                a["ly"] = b["ly"] + 18
    for p in placed:
        p["ly"] = min(h - pad_b - 6, max(pad_t + 12, p["ly"]))

    dots = []
    has_oc = any(m["is_oc"] for m in oc_metas)
    for p in placed:
        e, is_p, ocm = p["e"], p["is_p"], p["oc"]
        ov = e["overall"]
        x, y = p["x"], p["y"]
        is_oc = ocm["is_oc"]
        col = "var(--oc)" if is_oc else (suite_color_map.get(e["suite"], "var(--accent)") if is_p else "var(--neu)")
        r = 9.0 if is_oc else (8.5 if is_p else 6.0)
        tip = (f"{e['model']} ({e['quantization']}) · {e['label']} | {e['suite']} | "
               f"Score {ov['overall_score']:.2f} | Eff {ov['token_efficiency_score']:.2f} | {ov['mean_completion_tokens']:.1f} tok")
        halo = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="16" fill="{col}" opacity="0.20"/>' if (is_p or is_oc) else ""
        leader = (
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{p["lx"] + (4 if p["anchor"] == "end" else -4):.1f}" y2="{p["ly"] - 4:.1f}" '
            f'stroke="var(--muted)" stroke-width="1" opacity="0.55"/>'
            if abs((p["ly"] - 4) - y) > 8 else ""
        )
        txt_fill = "var(--oc)" if is_oc else ("var(--fg)" if is_p else "var(--muted)")
        txt_weight = "780" if is_oc else ("720" if is_p else "560")
        marker = (
            f'<polygon points="{x:.1f},{y - 9.5:.1f} {x + 9.5:.1f},{y:.1f} {x:.1f},{y + 9.5:.1f} {x - 9.5:.1f},{y:.1f}" '
            f'fill="{col}" stroke="var(--card)" stroke-width="2.2"/>'
            if is_oc else
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="var(--card)" stroke-width="2.2"/>'
        )
        dots.append(
            f'<g class="lb-click" data-idx="{p["idx"]}"><title>{escape(tip)}</title>{halo}{leader}'
            f'{marker}'
            f'<text x="{p["lx"]:.1f}" y="{p["ly"]:.1f}" font-size="11.5" font-weight="{txt_weight}" '
            f'text-anchor="{p["anchor"]}" fill="{txt_fill}" paint-order="stroke" stroke="var(--card)" stroke-width="4.5" stroke-linejoin="round">{escape(p["lbl"])}</text></g>'
        )

    legend_suites = "".join(
        f'<span class="legend-item"><span class="legend-dot" style="background:{col}"></span>{escape(s_name)} frontier</span>'
        for s_name, col in suite_color_map.items()
    )
    oc_leg = '<span class="legend-item"><span class="legend-dot" style="background:var(--oc);border-radius:2px;transform:rotate(45deg)"></span>OpenCAST steered</span>' if has_oc else ""
    return (
        f'<svg viewBox="0 0 {w} {h}" class="pareto-svg" style="max-width:1040px;width:100%" role="img" aria-label="Leaderboard Pareto Frontier">'
        f"{grid}{x_grid}"
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="var(--border)" stroke-width="1.6"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="var(--border)" stroke-width="1.6"/>'
        f'{"".join(front_paths)}{"".join(dots)}'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 12}" font-size="12" font-weight="600" text-anchor="middle" fill="var(--muted)">Mean completion tokens (← fewer is better)</text>'
        f'<text x="18" y="{pad_t + plot_h / 2:.1f}" font-size="12" font-weight="600" text-anchor="middle" fill="var(--muted)" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">Overall Score (↑ better)</text>'
        "</svg>"
        '<div class="legend">'
        f"{legend_suites}{oc_leg}"
        '<span class="legend-item"><span class="legend-dot" style="background:var(--neu)"></span>Dominated</span>'
        '<span class="legend-item">Solid step line = Pareto frontier · hover for exact values</span>'
        '</div>'
    )


_LB_EXTRA_CSS = """
/* === Artificial Analysis Clean Light (Default) + Linear Obsidian (Dark) === */
:root {
  --bg: #ffffff; --bg-2: #ffffff; --card: #ffffff; --card-2: #f8f9fb;
  --fg: #111827; --muted: #6b7280; --border: #e5e7eb; --track: #eef0f3;
  --accent: #111827; --accent-2: #4b5563; --accent-bg: #f3f4f6; --accent-2-bg: #f3f4f6;
  --pos: #15803d; --pos-bg: #ecfdf5; --neg: #b91c1c; --neg-bg: #fef2f2;
  --warn: #6b7280; --warn-bg: #f3f4f6; --gold: #374151; --bronze: #6b7280; --neu: #9ca3af;
  --stripe: #111827; --shadow: 0 1px 2px rgba(16,24,40,0.04); --shadow-lg: 0 6px 18px rgba(16,24,40,0.08);
  --oc: #0f766e; --oc-2: #15803d; --oc-bg: #ecfdf5; --oc-border: #a7f3d0;
  --oc-grad: #0f766e;
  --cap-warn: #b45309; --cap-warn-bg: #fef3c7; --cap-warn-bar: #d97706;
  --sky: #2563eb; --amber: #374151; --rose: #374151;
  --aa-good-bg: rgba(34,197,94,0.11); --aa-bad-bg: rgba(107,114,128,0.05);
  --aa-bar-stroke: rgba(17,24,39,0.16);
  --aa-openai: #1F1F1F;
  --hm-4-bg: #ecfdf5; --hm-4-fg: #166534;
  --hm-3-bg: #f0fdf4; --hm-3-fg: #15803d;
  --hm-2-bg: #f9fafb; --hm-2-fg: #4b5563;
  --hm-1-bg: #fef2f2; --hm-1-fg: #991b1b;
  --hm-0-bg: #fafafa; --hm-0-fg: #9ca3af;
  --hm-hi-bg: var(--hm-4-bg); --hm-hi-fg: var(--hm-4-fg);
  --hm-mid-bg: var(--hm-3-bg); --hm-mid-fg: var(--hm-3-fg);
  --hm-low-bg: var(--hm-2-bg); --hm-low-fg: var(--hm-2-fg);
  --hm-bad-bg: var(--hm-1-bg); --hm-bad-fg: var(--hm-1-fg);
}
[data-theme="dark"] {
  --bg: #0f1012; --bg-2: #141518; --card: #16171b; --card-2: #1c1d22;
  --fg: #f3f4f6; --muted: #8a8f98; --border: rgba(255,255,255,0.08); --track: rgba(255,255,255,0.08);
  --accent: #f4f4f5; --accent-2: #a1a1aa; --accent-bg: rgba(255,255,255,0.08); --accent-2-bg: rgba(255,255,255,0.06);
  --cap-warn: #fbbf24; --cap-warn-bg: rgba(251,191,36,0.14); --cap-warn-bar: #f59e0b;
  --pos: #86efac; --pos-bg: rgba(74,222,128,0.10); --neg: #fca5a5; --neg-bg: rgba(248,113,113,0.10);
  --warn: #a1a1aa; --warn-bg: rgba(255,255,255,0.06); --gold: #e4e4e7; --bronze: #a1a1aa; --neu: #71717a;
  --stripe: #f4f4f5; --shadow: 0 1px 0 rgba(255,255,255,0.03) inset; --shadow-lg: 0 8px 24px rgba(0,0,0,0.45);
  --oc: #86efac; --oc-2: #93c5fd; --oc-bg: rgba(74,222,128,0.10); --oc-border: rgba(74,222,128,0.28);
  --oc-grad: #16a34a;
  --sky: #93c5fd; --amber: #d4d4d8; --rose: #d4d4d8;
  --aa-good-bg: rgba(74,222,128,0.07); --aa-bad-bg: rgba(0,0,0,0.22);
  --aa-bar-stroke: rgba(255,255,255,0.38);
  --aa-openai: #E2E8F0;
  --hm-4-bg: rgba(255,255,255,0.09); --hm-4-fg: #f4f4f5;
  --hm-3-bg: rgba(255,255,255,0.05); --hm-3-fg: #d4d4d8;
  --hm-2-bg: rgba(255,255,255,0.025); --hm-2-fg: #a1a1aa;
  --hm-1-bg: transparent; --hm-1-fg: #71717a;
  --hm-0-bg: transparent; --hm-0-fg: #52525b;
  --hm-hi-bg: var(--hm-4-bg); --hm-hi-fg: var(--hm-4-fg);
  --hm-mid-bg: var(--hm-3-bg); --hm-mid-fg: var(--hm-3-fg);
  --hm-low-bg: var(--hm-2-bg); --hm-low-fg: var(--hm-2-fg);
  --hm-bad-bg: var(--hm-1-bg); --hm-bad-fg: var(--hm-1-fg);
}
body { background: var(--bg); color: var(--fg); }
.wrap { max-width: 1440px; padding: 20px 26px 52px; }
.topnav {
  position: static; background: var(--card); border-bottom: 1px solid var(--border); box-shadow: none;
  backdrop-filter: none; -webkit-backdrop-filter: none;
}
.topnav::after { display: none; }
.topnav-inner { max-width: 1440px; padding: 6px 26px; flex-wrap: nowrap; gap: 12px; }
.brand, .navlink, .theme-btn {
  box-sizing: border-box; min-height: 30px; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  padding: 5px 10px; border: 1px solid var(--border); border-radius: 8px;
  background: var(--card); color: var(--muted); font-family: inherit;
  font-size: 12px; font-weight: 600; line-height: 18px; text-decoration: none; white-space: nowrap;
}
.brand { flex-shrink: 0; color: var(--fg); font-weight: 700; letter-spacing: -0.02em; }
.brand-dot { width: 7px; height: 7px; flex-shrink: 0; border-radius: 50%; background: var(--fg); box-shadow: none; }
.brand:hover, .navlink:hover, .theme-btn:hover { background: var(--card-2); color: var(--fg); }
.navlink.active { background: var(--accent-bg); color: var(--fg); }
.theme-btn { cursor: pointer; }
.navlinks { flex-shrink: 0; gap: 4px; }
.navlinks > * { flex-shrink: 0; }
.nav-label-short { display: none; }
.nav-dd {
  position: relative; display: inline-block; margin: 0; padding: 0;
  border: 0; border-radius: 0; background: transparent; box-shadow: none;
}
.nav-dd > summary { list-style: none; cursor: pointer; user-select: none; }
.nav-dd > summary::-webkit-details-marker { display: none; }
.nav-dd > summary .dd-caret { font-size: 10px; opacity: 0.75; transition: transform 0.15s ease; }
.nav-dd[open] > summary .dd-caret { transform: rotate(180deg); }
.nav-dd-menu {
  position: absolute; right: 0; top: calc(100% + 6px); min-width: 220px; margin: 0;
  background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  box-shadow: var(--shadow-lg); padding: 4px; z-index: 60;
  flex-direction: column; gap: 2px;
}
.nav-dd:not([open]) > .nav-dd-menu { display: none; }
.nav-dd[open] > .nav-dd-menu { display: flex; }
.nav-dd-item {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  padding: 6px 8px; border-radius: 6px; text-decoration: none;
  color: var(--fg); font-size: 12px; font-weight: 560; white-space: nowrap;
}
.nav-dd-item:hover { background: var(--card-2); }
.nav-dd-item.active { background: var(--accent-bg); color: var(--fg); font-weight: 700; }
.nav-dd-sub { font-size: 11px; color: var(--muted); font-weight: 500; }
@media (max-width: 680px) {
  .topnav-inner { padding: 6px 12px; gap: 8px; }
  .nav-label-full { display: none; }
  .nav-label-short { display: inline; }
  .navlinks .navlink, .navlinks .theme-btn { padding-right: 8px; padding-left: 8px; }
  .navlinks { flex: 1 1 auto; min-width: 0; overflow-x: auto; flex-wrap: nowrap; scrollbar-width: none; }
  .navlinks::-webkit-scrollbar { display: none; }
  .nav-dd-menu {
    position: fixed; top: 49px; right: 12px; left: 12px; min-width: 0;
    max-height: calc(100vh - 61px); overflow-y: auto;
  }
}

.pareto-svg { max-width: none !important; width: 100% !important; height: auto; display: block; }

/* Clean Unified KPI Cards */
.grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0 0 16px; }
@media (max-width: 960px) { .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 12px; padding: 14px 16px; box-shadow: var(--shadow);
}
.card .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }
.card .value { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 1.58rem; font-weight: 700; letter-spacing: -0.025em; margin: 4px 0 2px; font-variant-numeric: tabular-nums; color: var(--fg); }
.card .meta { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

.oc-badge {
  display: inline-flex; align-items: center; gap: 3px; padding: 2px 7px; border-radius: 6px;
  font-size: 10.5px; font-weight: 700; white-space: nowrap;
  background: var(--oc-bg); color: var(--oc); border: 1px solid var(--oc-border);
}
.oc-badge.lg { padding: 3px 9px; font-size: 11px; }
.delta-pill {
  display: inline-flex; align-items: center; gap: 3px; padding: 2px 7px; border-radius: 6px;
  font-size: 10.5px; font-weight: 650; white-space: nowrap;
}
.delta-pill.pos { background: var(--pos-bg); color: var(--pos); border: 1px solid color-mix(in srgb, var(--pos) 25%, transparent); }
.delta-pill.neg { background: var(--neg-bg); color: var(--neg); border: 1px solid color-mix(in srgb, var(--neg) 25%, transparent); }
.loc-badge {
  display: inline-flex; align-items: center; padding: 1px 6px; border-radius: 6px;
  font-size: 10px; font-weight: 650; letter-spacing: 0.02em;
  background: var(--accent-bg); color: var(--accent-2); border: 1px solid var(--border);
}
.pill { border-radius: 6px; font-size: 10.5px; padding: 2px 7px; }
.quant-tag { border-radius: 6px; font-family: ui-monospace, monospace; font-size: 10.5px; }

/* Artificial Analysis-style Full-Width Pareto Chart Panel */
.lb-pareto-head {
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  margin: 18px 0 10px;
}
.lb-pareto-head h2 { margin: 0; font-size: 1.05rem; font-weight: 700; letter-spacing: -0.015em; }
.lb-pareto-ctrl { display: inline-flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
.lb-pareto-ctrl label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; font-size: 12px; color: var(--fg); }
.lb-metric-tabs { display: inline-flex; gap: 2px; background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; padding: 3px; }
.lb-mtab {
  border: none; background: transparent; color: var(--muted); padding: 4px 11px; border-radius: 6px;
  font-size: 11.5px; font-weight: 600; cursor: pointer; white-space: nowrap;
}
.lb-mtab:hover { color: var(--fg); }
.lb-mtab.active { background: var(--card); color: var(--fg); box-shadow: 0 1px 2px rgba(0,0,0,0.06); }
.chart-card {
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 16px 18px; box-shadow: var(--shadow); margin-bottom: 20px;
}
.aa-legend {
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px;
  margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border);
  font-size: 12px; color: var(--fg);
}
.aa-leg-item { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; }
.aa-leg-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.aa-leg-sq { width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex-shrink: 0; }
.aa-leg-line { width: 18px; border-top: 2px dotted var(--fg); display: inline-block; }
.lb-pdot { cursor: pointer; transition: opacity .12s; }
.lb-pareto-plot.has-hover .lb-pdot { opacity: 0.22; }
.lb-pareto-plot.has-hover .lb-pdot.is-hover { opacity: 1; }
.aa-leg-solid {
  width: 11px; height: 11px; border-radius: 3px; display: inline-block; flex-shrink: 0;
  background: var(--fg);
}
.aa-leg-hatch {
  width: 11px; height: 11px; border-radius: 3px; display: inline-block; flex-shrink: 0;
  border: 1.4px solid var(--fg);
  background: repeating-linear-gradient(
    -45deg,
    color-mix(in srgb, var(--fg) 14%, transparent),
    color-mix(in srgb, var(--fg) 14%, transparent) 2px,
    color-mix(in srgb, var(--fg) 50%, transparent) 2px,
    color-mix(in srgb, var(--fg) 50%, transparent) 3.5px
  );
}
.aa-leg-sep { width: 1px; height: 12px; background: var(--border); display: inline-block; margin: 0 2px; }
.aa-leg-hint { margin-left: auto; color: var(--muted); font-size: 11px; }
.v5-hero-scroll { overflow-x: auto; overflow-y: hidden; scrollbar-width: thin; }
.v5-hero-svg { display: block; width: 100%; height: auto; }
.v5-hero-group { cursor: pointer; outline: none; transition: opacity .12s ease; }
.v5-hero-plot.has-hover .v5-hero-group { opacity: 0.28; }
.v5-hero-plot.has-hover .v5-hero-group.is-hover { opacity: 1; }
.v5-hero-group:focus .v5-hero-pts-bar { stroke: var(--fg); stroke-width: 2; }
.v5-hero-val-pts { fill: var(--fg); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-weight: 750; font-variant-numeric: tabular-nums; pointer-events: none; }
.v5-hero-val-eff { fill: var(--muted); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-weight: 680; font-variant-numeric: tabular-nums; pointer-events: none; }
.v5-hero-lbl { fill: var(--fg); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 12px; font-weight: 680; pointer-events: none; }
.v5-hero-sub { fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; font-variant-numeric: tabular-nums; pointer-events: none; }
.v5-hero-axis-title { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 10.5px; font-weight: 700; pointer-events: none; }

/* Segmented View Switcher & Compact Filters */
.lb-toolbar-head {
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  margin: 20px 0 10px;
}
.lb-toolbar-head h2 { margin: 0; font-size: 1.05rem; font-weight: 700; letter-spacing: -0.015em; }
.view-bar {
  display: inline-flex; flex-wrap: wrap; gap: 2px; padding: 3px;
  background: var(--card-2); border: 1px solid var(--border); border-radius: 9px;
}
.view-btn {
  border: 1px solid transparent; background: transparent; color: var(--muted);
  border-radius: 7px; padding: 5px 12px; font-size: 12px; font-weight: 600; cursor: pointer; white-space: nowrap;
}
.view-btn:hover { color: var(--fg); }
.view-btn.active { background: var(--card); color: var(--fg); box-shadow: 0 1px 2px rgba(0,0,0,0.06); }

.filters {
  background: var(--card-2); border: 1px solid var(--border); border-bottom: none; border-radius: 12px 12px 0 0;
  padding: 10px 14px; margin: 0; gap: 8px; display: flex; flex-wrap: wrap; align-items: center;
}
.filters.filters-standalone {
  border-bottom: 1px solid var(--border); border-radius: 12px; margin-bottom: 14px;
}
.filters input[type="search"], .filters select {
  background: var(--card); color: var(--fg); border: 1px solid var(--border); border-radius: 8px;
  padding: 6px 10px; font-size: 12px;
}
.filters label { font-size: 12px; white-space: nowrap; }
.scope-chips { display: inline-flex; gap: 3px; }
.scope-chip {
  border: 1px solid var(--border); background: var(--card); color: var(--muted);
  padding: 5px 10px; border-radius: 8px; font-size: 11.5px; font-weight: 600;
  cursor: pointer; white-space: nowrap;
}
.scope-chip:hover { color: var(--fg); }
.scope-chip.active { border-color: var(--fg); background: var(--fg); color: var(--bg); }

/* Clean Horizontal-Hairline Table */
.lb-tbl-panel { display: block; }
.lb-tbl-panel.hidden, .lb-dyn-panel.hidden { display: none; }
.table-wrap { border: 1px solid var(--border); border-radius: 0 0 12px 12px; background: var(--card); box-shadow: var(--shadow); overflow-x: auto; }
#lb-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
#lb-table thead th {
  background: var(--card-2); font-size: 10.5px; font-weight: 650;
  text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted);
  padding: 10px 9px; border-bottom: 1px solid var(--border); border-right: none;
  white-space: nowrap;
}
#lb-table thead th.hc { text-align: center; width: 38px; padding: 10px 4px; }
#lb-table thead th.sortable { cursor: pointer; user-select: none; transition: color .12s, background .12s; }
#lb-table thead th.sortable:hover { color: var(--fg); background: var(--accent-bg); }
#lb-table thead th.sort-desc, #lb-table thead th.sort-asc { color: var(--fg); }
#lb-table thead th.sort-desc::after { content: " ▼"; font-size: 9px; opacity: 0.85; }
#lb-table thead th.sort-asc::after { content: " ▲"; font-size: 9px; opacity: 0.85; }
#lb-table tbody td {
  padding: 10px 9px; border-bottom: 1px solid var(--border); border-right: none;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums;
  vertical-align: middle; white-space: nowrap;
}
#lb-table tbody tr:last-child td { border-bottom: none; }
#lb-table tbody tr:hover { background: var(--card-2); }
.rank-badge { background: transparent; border: none; color: var(--muted); font-family: ui-monospace, monospace; font-size: 12px; font-weight: 600; min-width: 22px; }
.lb-model-cell { display: flex; flex-direction: column; gap: 3px; white-space: normal; min-width: 230px; font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif; }
.lb-model-top { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 13px; }
.lb-model-sub { font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
.effort-pill {
  display: inline-block; padding: 1px 6px; border-radius: 5px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; font-weight: 650;
  background: var(--card-2); color: var(--muted); border: 1px solid var(--border);
}
.effort-pill.eff-hi { background: color-mix(in srgb, var(--sky) 12%, transparent); color: var(--sky); border-color: color-mix(in srgb, var(--sky) 28%, transparent); }
.effort-pill.eff-off { opacity: 0.78; }
.cap-pill {
  display: inline-block; padding: 1px 6px; border-radius: 5px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; font-weight: 650;
  background: var(--card-2); color: var(--muted); border: 1px solid var(--border);
}
.cap-pill.cap-warn {
  background: var(--cap-warn-bg); color: var(--cap-warn);
  border-color: color-mix(in srgb, var(--cap-warn-bar) 45%, transparent);
}
.aa-leg-cap {
  width: 12px; height: 4px; border-radius: 2px; background: var(--cap-warn-bar); display: inline-block;
}

/* Inline Score, No-Refusals, Vision & Kernel Speedup Cells */
.lb-score-col { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }
.lb-score-col strong { font-size: 12.5px; color: var(--fg); }
.lb-txt-val { font-weight: 700; color: var(--fg); font-size: 12px; }
.lb-noref-hi { font-weight: 700; color: var(--sky); font-size: 12.5px; }
.lb-noref-same { color: var(--muted); font-size: 12px; }
.lb-noref-sub { font-size: 10px; color: var(--muted); font-weight: 500; }
.lb-score-bar { width: 58px; height: 4px; border-radius: 999px; background: var(--track); overflow: hidden; display: block; }
.lb-score-bar > span { display: block; height: 100%; border-radius: 999px; background: var(--fg); }
.lb-score-bar.noref > span { background: var(--sky); }
.lb-score-bar.txt > span { background: var(--fg); }
.lb-score-bar.kern > span { background: var(--accent-2); }
.lb-kval { font-weight: 700; color: var(--fg); font-size: 12px; }
.vpill {
  display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 650; min-width: 40px; text-align: center;
}
.v-hi { background: color-mix(in srgb, var(--sky) 12%, transparent); color: var(--sky); border: 1px solid color-mix(in srgb, var(--sky) 24%, transparent); }
.v-mid { background: var(--card-2); color: var(--fg); border: 1px solid var(--border); }
.v-zero { background: transparent; color: var(--muted); border: 1px solid var(--border); opacity: 0.75; }
.eff-chip {
  display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11.5px; font-weight: 650;
  background: var(--card-2); color: var(--fg); border: 1px solid var(--border);
}
/* Soft Pastel Language Heatmap Cells */
td.hm-td { text-align: center !important; padding: 8px 4px !important; font-weight: 650; font-size: 11.5px; }
td.hm-4 { background: var(--hm-4-bg); color: var(--hm-4-fg); }
td.hm-3 { background: var(--hm-3-bg); color: var(--hm-3-fg); }
td.hm-2 { background: var(--hm-2-bg); color: var(--hm-2-fg); }
td.hm-1 { background: var(--hm-1-bg); color: var(--hm-1-fg); }
td.hm-0 { background: var(--hm-0-bg); color: var(--hm-0-fg); }
td.hm-na { color: var(--muted); font-weight: 400; }

/* View 2: Podium + Cards */
.lb-podium { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 14px; margin-bottom: 14px; }
.lb-pod-card {
  position: relative; overflow: hidden; cursor: pointer;
  background: var(--card); border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow);
  padding: 18px 20px; display: flex; flex-direction: column; gap: 10px; transition: border-color .15s;
}
.lb-pod-card:hover { border-color: var(--muted); }
.lb-pod-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.lb-pod-score { font-family: ui-monospace, monospace; font-size: 1.75rem; font-weight: 750; font-variant-numeric: tabular-nums; line-height: 1; }
.lb-pod-name { font-size: 0.98rem; font-weight: 700; line-height: 1.25; }
.lb-pod-badges { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
.lb-pod-sparks { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px 12px; }
.lb-spark { display: flex; flex-direction: column; gap: 3px; }
.lb-spark-h { display: flex; justify-content: space-between; font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); }
.lb-spark-t { height: 4px; border-radius: 999px; background: var(--track); overflow: hidden; }
.lb-spark-f { height: 100%; border-radius: 999px; background: var(--fg); }
.lb-pod-foot { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px; padding-top: 8px; border-top: 1px solid var(--border); font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); }
.lb-card-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 12px; }
.lb-mcard {
  cursor: pointer; background: var(--card); border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow);
  padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; transition: border-color .12s;
}
.lb-mcard:hover { border-color: var(--muted); }
.lb-mcard-top { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
.lb-mcard-score { font-family: ui-monospace, monospace; font-size: 1.25rem; font-weight: 750; }

/* View 3: Score Bars */
.lb-sbars { display: flex; flex-direction: column; gap: 10px; }
.lb-sbar-row {
  cursor: pointer; background: var(--card); border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow);
  padding: 13px 18px; display: grid; grid-template-columns: 32px minmax(220px, 1.15fr) minmax(240px, 1.65fr) minmax(150px, 0.7fr);
  gap: 12px; align-items: center; transition: border-color .12s;
}
.lb-sbar-row:hover { border-color: var(--muted); }
.lb-sbar-info { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.lb-sbar-name { font-weight: 700; font-size: 13.5px; display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
.lb-sbar-sub { font-size: 11.5px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
.lb-sbar-tracks { display: flex; flex-direction: column; gap: 6px; }
.lb-sbar-line { display: grid; grid-template-columns: 62px 1fr 56px; gap: 8px; align-items: center; }
.lb-sbar-lbl { font-size: 10.5px; text-transform: uppercase; font-weight: 650; color: var(--muted); }
.lb-sbar-bg { height: 7px; border-radius: 999px; background: var(--track); overflow: hidden; }
.lb-sbar-fill { height: 100%; border-radius: 999px; background: var(--fg); }
.lb-sbar-fill.oc { background: var(--oc); }
.lb-sbar-fill.eff { background: var(--accent-2); }
.lb-sbar-val { font-family: ui-monospace, monospace; font-size: 12px; font-weight: 700; text-align: right; }
.lb-sbar-meta { text-align: right; font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; align-items: flex-end; }
@media (max-width: 860px) {
  .lb-sbar-row { grid-template-columns: 32px 1fr; }
  .lb-sbar-tracks, .lb-sbar-meta { grid-column: 1 / -1; text-align: left; align-items: flex-start; }
}

/* View 4: Category Heatmap Matrix */
.lb-matrix-wrap { background: var(--card); border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow); overflow-x: auto; }
.lb-matrix-tbl { width: 100%; border-collapse: collapse; font-family: ui-monospace, monospace; font-size: 12px; font-variant-numeric: tabular-nums; }
.lb-matrix-tbl th, .lb-matrix-tbl td { padding: 9px 9px; border-bottom: 1px solid var(--border); text-align: center; white-space: nowrap; }
.lb-matrix-tbl th.m-sticky, .lb-matrix-tbl td.m-sticky {
  text-align: left; position: sticky; left: 0; z-index: 2; background: var(--card);
  border-right: 1px solid var(--border); padding: 9px 14px; min-width: 240px; white-space: normal;
  font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif;
}
.lb-matrix-tbl thead th.m-sticky { background: var(--card-2); z-index: 3; }
.hm-cell { font-weight: 650; border-radius: 6px; padding: 3px 7px; display: inline-block; min-width: 44px; }
.hm-hi { background: var(--hm-hi-bg); color: var(--hm-hi-fg); }
.hm-mid { background: var(--hm-mid-bg); color: var(--hm-mid-fg); }
.hm-low { background: var(--hm-low-bg); color: var(--hm-low-fg); }
.hm-bad { background: var(--hm-bad-bg); color: var(--hm-bad-fg); }
.hm-na { color: var(--muted); font-weight: 400; }

/* View 5: Artificial Analysis-style Evaluation Bars */
.aa-eval-view { display: flex; flex-direction: column; gap: 14px; }
.aa-eval-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; }
.aa-eval-head h3 { margin: 0 0 3px; font-size: 1.12rem; line-height: 1.25; letter-spacing: -0.015em; }
.aa-eval-sub { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.45; }
.aa-eval-count { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.aa-group-pills { display: flex; flex-wrap: wrap; gap: 7px; }
.aa-group-pill {
  border: 1px solid var(--border); border-radius: 999px; background: var(--card); color: var(--muted);
  padding: 5px 12px; font-size: 11.5px; font-weight: 600; line-height: 1.2; cursor: pointer; white-space: nowrap;
}
.aa-group-pill:hover { color: var(--fg); border-color: var(--muted); }
.aa-group-pill.active { background: var(--fg); border-color: var(--fg); color: var(--bg); }
.aa-group-pill:focus-visible, .aa-run-action:focus-visible { outline: 2px solid var(--fg); outline-offset: 2px; }
.aa-eval-layout { display: grid; grid-template-columns: minmax(0, 1fr) 310px; gap: 18px; align-items: start; }
.aa-chart-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; min-width: 0; }
.aa-chart-card {
  position: relative; min-width: 0; padding: 15px 14px 8px; background: var(--card);
  border: 1px solid var(--border); border-radius: 10px; box-shadow: none;
}
.aa-chart-card.aa-chart-featured { border-top: 2px solid var(--fg); }
.aa-chart-head { min-height: 42px; padding: 0 3px; }
.aa-chart-card.aa-has-overflow .aa-chart-head { padding-right: 38px; }
.aa-chart-title { margin: 0; font-size: 13.5px; font-weight: 750; line-height: 1.3; letter-spacing: -0.01em; }
.aa-chart-title-btn {
  appearance: none; display: inline-flex; align-items: center; gap: 6px; max-width: 100%;
  margin: 0; padding: 0; border: 0; border-radius: 4px; background: transparent; color: var(--fg);
  font: inherit; letter-spacing: inherit; line-height: inherit; text-align: left; cursor: pointer;
}
.aa-chart-title-label { min-width: 0; overflow-wrap: anywhere; }
.aa-chart-title-icon {
  display: inline-grid; place-items: center; flex: 0 0 auto; width: 14px; height: 14px;
  border: 1px solid var(--muted); border-radius: 50%; color: var(--muted);
  font-size: 9px; font-weight: 800; line-height: 1;
}
.aa-chart-title-btn:hover { color: var(--accent); text-decoration: underline; text-decoration-style: dotted; text-underline-offset: 3px; }
.aa-chart-title-btn:hover .aa-chart-title-icon { color: var(--accent); border-color: var(--accent); }
.aa-chart-title-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
.aa-chart-sub { margin: 3px 0 0; color: var(--muted); font-size: 11px; line-height: 1.35; }
.aa-chart-expand {
  position: absolute; top: 11px; right: 11px; z-index: 2;
  width: 28px; height: 28px; display: inline-grid; place-items: center; padding: 0;
  border: 1px solid var(--border); border-radius: 7px; background: var(--card-2); color: var(--muted); cursor: pointer;
}
.aa-chart-expand[hidden] { display: none; }
.aa-chart-expand:hover { color: var(--fg); border-color: var(--muted); background: var(--accent-bg); }
.aa-chart-expand:focus-visible { outline: 2px solid var(--fg); outline-offset: 2px; }
.aa-chart-expand svg { width: 15px; height: 15px; }
.lb-detail-backdrop { padding: 16px; }
.lb-detail-dialog { box-sizing: border-box; }
.lb-detail-dialog.lb-eval-dialog { width: min(680px, 100%); }
.lb-detail-dialog.lb-chart-dialog { width: min(1180px, 100%); }
.lb-chart-modal-sub { margin: 0 0 10px; color: var(--muted); font-size: 12px; line-height: 1.45; }
.lb-chart-modal-scroll {
  max-height: calc(90vh - 150px); overflow: auto; padding: 10px; scrollbar-width: thin;
  background: var(--card-2); border: 1px solid var(--border); border-radius: 10px;
}
.lb-chart-modal-scroll .aa-chart-svg { width: 100%; min-width: 560px; height: 60vh; min-height: 320px; max-height: 620px; }
.lb-eval-summary { padding-top: 4px; }
.lb-eval-description { margin: 0 0 16px; font-size: 0.95rem; line-height: 1.6; }
.lb-eval-facts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.lb-eval-fact { padding: 12px 14px; background: var(--card-2); border: 1px solid var(--border); border-radius: 10px; }
.lb-eval-fact h4 { margin: 0 0 5px; color: var(--muted); font-size: 0.7rem; font-weight: 740; letter-spacing: 0.055em; text-transform: uppercase; }
.lb-eval-fact p { margin: 0; font-size: 0.82rem; line-height: 1.5; }
.lb-eval-task { margin-top: 12px; color: var(--muted); font-size: 0.75rem; overflow-wrap: anywhere; }
.lb-eval-task code { color: var(--fg); font-size: 0.75rem; }
@media (max-width: 560px) {
  .lb-detail-backdrop { padding: 10px; }
  .lb-detail-dialog { max-height: calc(100vh - 20px); padding: 18px; border-radius: 14px; }
  .lb-detail-dialog.lb-chart-dialog { padding: 14px; }
  .lb-chart-modal-scroll { max-height: calc(100vh - 180px); padding: 6px; }
  .lb-chart-modal-scroll .aa-chart-svg { min-width: 480px; }
  .lb-eval-facts { grid-template-columns: 1fr; }
}
.aa-chart-unit, .aa-axis-tick { fill: var(--muted); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 9px; font-variant-numeric: tabular-nums; pointer-events: none; }
.aa-chart-unit { font-size: 10px; font-weight: 700; }
.aa-chart-scroll { overflow-x: auto; overflow-y: hidden; scrollbar-width: thin; }
.aa-chart-svg { display: block; width: 100%; min-width: 0; height: auto; }
.aa-chart-empty {
  min-height: 210px; display: grid; place-items: center; color: var(--muted);
  font-size: 12px; text-align: center; padding: 20px;
}
.aa-grid-line { stroke: var(--border); stroke-width: 1; stroke-dasharray: 3 4; }
.aa-bar { cursor: pointer; outline: none; }
.aa-bar-rect { stroke: var(--aa-bar-stroke); stroke-width: 1; transition: opacity .12s ease; }
.aa-bar:hover .aa-bar-rect { opacity: .78; }
.aa-bar:focus .aa-bar-rect { stroke: var(--fg); stroke-width: 2; }
.aa-bar-value { fill: var(--fg); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 9px; font-weight: 650; font-variant-numeric: tabular-nums; pointer-events: none; }
.aa-bar-label { fill: var(--muted); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 10px; pointer-events: none; }
.aa-run-panel {
  position: sticky; top: 12px; min-width: 0; overflow: hidden;
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; box-shadow: var(--shadow);
}
.aa-run-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 13px 14px 10px; }
.aa-run-head h3 { margin: 0; font-size: 13px; font-weight: 750; }
.aa-run-count { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.aa-search-wrap { position: relative; padding: 0 12px 11px; border-bottom: 1px solid var(--border); }
.aa-search-icon { position: absolute; left: 23px; top: 7px; width: 14px; height: 14px; color: var(--muted); pointer-events: none; }
.aa-run-search {
  box-sizing: border-box; width: 100%; padding: 7px 9px 7px 31px;
  border: 1px solid var(--border); border-radius: 7px; outline: none;
  background: var(--card-2); color: var(--fg); font-size: 12px;
}
.aa-run-search:focus { border-color: var(--muted); box-shadow: 0 0 0 2px var(--accent-bg); }
.aa-run-list { max-height: 560px; overflow-y: auto; padding: 7px 9px; scrollbar-width: thin; }
.aa-model-group { padding: 5px 0 7px; }
.aa-model-group + .aa-model-group { border-top: 1px solid var(--border); }
.aa-model-head {
  display: grid; grid-template-columns: auto auto minmax(0, 1fr) auto; align-items: center; gap: 7px;
  padding: 5px 4px; cursor: pointer; border-radius: 6px;
}
.aa-model-head:hover { background: var(--card-2); }
.aa-model-name { min-width: 0; font-size: 12px; font-weight: 700; line-height: 1.3; overflow-wrap: anywhere; }
.aa-model-count { color: var(--muted); font-size: 10px; font-variant-numeric: tabular-nums; }
.aa-provider-dot { width: 9px; height: 9px; border-radius: 50%; box-shadow: 0 0 0 1px var(--aa-bar-stroke); flex-shrink: 0; }
.aa-run-children { display: flex; flex-direction: column; gap: 1px; margin-left: 7px; padding-left: 11px; border-left: 1px solid var(--border); }
.aa-run-item {
  display: grid; grid-template-columns: auto minmax(0, 1fr); align-items: start; gap: 8px;
  padding: 6px 5px; border-radius: 6px; cursor: pointer;
}
.aa-run-item:hover { background: var(--card-2); }
.aa-run-item input, .aa-model-head input { width: 14px; height: 14px; margin: 1px 0 0; accent-color: var(--fg); cursor: pointer; }
.aa-run-copy { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.aa-run-primary { font-size: 11.5px; line-height: 1.35; overflow-wrap: anywhere; }
.aa-run-secondary { color: var(--muted); font-size: 10px; line-height: 1.3; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.aa-run-empty { padding: 24px 12px; color: var(--muted); font-size: 12px; text-align: center; }
.aa-run-actions { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; padding: 10px 12px; border-top: 1px solid var(--border); background: var(--card-2); }
.aa-run-action {
  border: 1px solid var(--border); border-radius: 6px; background: var(--card); color: var(--fg);
  padding: 6px 5px; font-size: 11px; font-weight: 650; cursor: pointer;
}
.aa-run-action:hover { border-color: var(--muted); }
@media (max-width: 1280px) {
  .aa-eval-layout { grid-template-columns: minmax(0, 1fr) 280px; }
  .aa-chart-grid { grid-template-columns: 1fr; }
}
@media (max-width: 900px) {
  .aa-eval-layout { grid-template-columns: 1fr; }
  .aa-run-panel { position: static; order: -1; }
  .aa-run-list { max-height: 360px; }
  .aa-chart-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .aa-chart-svg { min-width: 480px; }
}
@media (max-width: 680px) {
  .lb-pareto-ctrl, .lb-metric-tabs { max-width: 100%; }
  .lb-metric-tabs { flex-wrap: wrap; }
  .lb-mtab { white-space: normal; }
  .filters input[type="search"], .filters select { box-sizing: border-box; width: 100%; min-width: 0; max-width: 100%; }
  .filters .scope-chips { max-width: 100%; flex-wrap: wrap; }
  .aa-chart-grid { grid-template-columns: 1fr; }
  .aa-eval-head { align-items: flex-start; flex-direction: column; }
  .aa-group-pills { flex-wrap: nowrap; max-width: 100%; overflow-x: auto; padding-bottom: 4px; }
  .aa-group-pill { flex-shrink: 0; }
}
@media (prefers-reduced-motion: reduce) { .aa-bar-rect { transition: none; } }
"""


_LB_JS = r"""
(function(){
  const q = document.getElementById('lb-search');
  const fSuite = document.getElementById('lb-suite');
  const fQuant = document.getElementById('lb-quant');
  const fBack = document.getElementById('lb-backend');
  const fCfg = document.getElementById('lb-config');
  const fCap = document.getElementById('lb-cap');
  const fPareto = document.getElementById('lb-pareto');
  const fOc = document.getElementById('lb-oc-only');
  const fZoom = document.getElementById('lb-pareto-zoom');
  const fSort = document.getElementById('lb-sort');
  const filterBar = document.querySelector('.filters');
  const tbl = document.getElementById('lb-table');
  const tblPanel = document.getElementById('lb-panel-table');
  const dynPanel = document.getElementById('lb-panel-dyn');
  const paretoBox = document.getElementById('lb-pareto-box');
  const chartBox = document.getElementById('lb-chart');
  const kpiGrid = document.getElementById('lb-kpi-grid');
  const rawEl = document.getElementById('opencast-leaderboard-data');
  const viewBtns = Array.from(document.querySelectorAll('.view-btn[data-view]'));
  const scopeBtns = Array.from(document.querySelectorAll('.scope-chip[data-scope]'));
  const metricBtns = Array.from(document.querySelectorAll('.lb-mtab[data-metric]'));
  const heroSortBtns = Array.from(document.querySelectorAll('.lb-mtab[data-hero-sort]'));
  if (!rawEl) return;
  const allData = JSON.parse(rawEl.textContent || '[]');
  const tbody = tbl ? tbl.querySelector('tbody') : null;

  // Default to Artificial Analysis Clean Light unless user explicitly saved dark
  try {
    const savedTheme = localStorage.getItem('oc_theme');
    if (!savedTheme || savedTheme === 'light') {
      document.documentElement.removeAttribute('data-theme');
      const tb = document.getElementById('oc-theme-btn');
      if (tb) tb.textContent = 'Dark';
    }
  } catch (e) {}

  const AA_PROVIDER_COLORS = __AA_PROVIDER_COLORS__;
  const AA_DOMAIN_META = __AA_DOMAIN_META__;
  const VALID_VIEWS = ['table', 'cards', 'bars', 'matrix', 'aa'];
  let currentView = 'aa';
  let currentScope = 'all';
  let aaActiveGroup = 'All';
  let aaRunSearch = '';
  let aaRunListScroll = 0;
  let aaCurrentItems = [];
  const aaHiddenRuns = new Set();
  // Start with one run per base model; explicit toggles switch to a custom selection.
  let aaSelectionMode = 'best';
  const hasVisionSuite = allData.some(e => e._vision_score != null);
  const isPointsSuite = allData.some(e => (e.overall && (e.overall.scoring_mode === 'points' || e.overall.max_points != null)));
  if (isPointsSuite) aaActiveGroup = 'Categories';
  let heroSortMode = 'points';
  const maxPointsSuite = isPointsSuite
    ? Math.max(100, ...allData.map(e => Number((e.overall && e.overall.max_points) || 0)))
    : 100;
  function fmtPts(v, mx) {
    if (typeof v !== 'number' || !isFinite(v)) return '—';
    const base = v.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    return mx ? (base + ' / ' + Number(mx).toLocaleString('en-US')) : base;
  }
  let paretoMetric = hasVisionSuite ? 'text' : 'overall';
  let activeSortKey = 'score';
  let activeSortDir = -1;
  try {
    const qp = new URLSearchParams(window.location.search).get('view');
    const saved = localStorage.getItem('oc_lb_view');
    if (qp && VALID_VIEWS.includes(qp)) currentView = qp;
    else if (saved && VALID_VIEWS.includes(saved)) currentView = saved;
  } catch (e) {}
  if (isPointsSuite && currentView !== 'aa' && currentView !== 'table') currentView = 'aa';

  // Default zoom ON automatically when low outlier stretches Y-axis heavily
  if (fZoom && allData.length >= 4) {
    const ys0 = allData.map(e => e.overall.overall_score).sort((a, b) => a - b);
    const med = ys0[Math.floor(ys0.length / 2)];
    if (ys0[0] < 55 && med >= 68 && (ys0[ys0.length - 1] - ys0[0]) > 35) {
      fZoom.checked = true;
    }
  }

  function esc(s) {
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  }
  function fmtTok(v) {
    return (typeof v === 'number' && isFinite(v)) ? (v >= 1000 ? (v / 1000).toFixed(1) + 'k' : v.toFixed(0)) : '—';
  }
  function ocBadgeHtml(e, lg) {
    const oc = e._oc || {};
    if (!oc.is_oc) return '';
    return '<span class="oc-badge' + (lg ? ' lg' : '') + '">⚡ ' + esc(oc.tag || 'OpenCAST') + '</span>';
  }
  function deltaHtml(e) {
    const oc = e._oc || {};
    if (!oc.is_oc || oc.score_delta == null) return '';
    const sgn = oc.score_delta >= 0 ? '+' : '';
    const cls = oc.score_delta >= 0 ? 'pos' : 'neg';
    let txt = sgn + oc.score_delta.toFixed(2) + ' vs Stock';
    if (oc.tok_pct != null) txt += ' · ' + (oc.tok_pct > 0 ? '+' : '') + oc.tok_pct.toFixed(1) + '% tok';
    return '<span class="delta-pill ' + cls + '">' + esc(txt) + '</span>';
  }
  function cfgBadgeHtml(ci) {
    if (!ci || !ci.has_config) return '<span class="muted">no cfg</span>';
    if (ci.status === 'lossless') return '<span class="pill pos">LOSSLESS</span>';
    if (ci.status === 'lossy') return '<span class="pill neg">LOSSY</span>';
    return '<span class="pill">CONFIG</span>';
  }
  function niceRange(lo, hi, hardMin, hardMax, padFrac, minSpan, ticks) {
    let span = hi - lo;
    if (span < minSpan) {
      const mid = (lo + hi) / 2;
      lo = mid - minSpan / 2;
      hi = mid + minSpan / 2;
      span = minSpan;
    }
    lo -= span * padFrac;
    hi += span * padFrac;
    if (hardMin !== null) lo = Math.max(hardMin, lo);
    if (hardMax !== null) hi = Math.min(hardMax, hi);
    if (hi - lo < 1e-6) hi = lo + minSpan;
    const rawStep = (hi - lo) / Math.max(1, ticks - 1);
    const mag = rawStep > 0 ? Math.pow(10, Math.floor(Math.log10(rawStep))) : 1;
    const norm = rawStep / mag;
    const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
    let tLo = Math.floor(lo / step) * step;
    let tHi = Math.ceil(hi / step) * step;
    if (hardMin !== null) tLo = Math.max(hardMin, tLo);
    if (hardMax !== null) tHi = Math.min(hardMax, tHi);
    if (tHi - tLo < step) tHi = tLo + step;
    const vals = [];
    for (let v = tLo; v <= tHi + step * 1e-6 && vals.length < 12; v += step) vals.push(Math.round(v * 1e6) / 1e6);
    return [tLo, tHi, vals];
  }

  const CAT_LABELS = {
    agentic_tools: 'Tools', coding_exec: 'Coding', coding: 'Coding', ml_kernels: 'ML & Kernels',
    llm_kernels: 'LLM Kernels', ml_opt: 'ML Optimization', algorithms: 'Algorithms', compilers: 'Compilers', systems: 'Systems',
    databases: 'Databases & SQL', physics_control: 'Physics & Control', decision_reasoning: 'Decision & Bayes',
    agentic_planning: 'Agentic Planning', retrieval_infra: 'Retrieval & ANN',
    math_science: 'Math', grounding: 'Grounding', language: 'Language', reasoning: 'Reasoning',
    multimodal: 'Vision', safety: 'Safety', multilingual: 'Multiling.', creative: 'Creative',
  };
  function catShort(k) { return Object.prototype.hasOwnProperty.call(CAT_LABELS, k) ? CAT_LABELS[k] : k; }

  function getProvider(e) {
    const m = String(e.model || '').toLowerCase();
    if (m.includes('gemini') || m.includes('gemma')) return { name: 'Google', color: '#22c55e' };
    if (m.includes('deepseek')) return { name: 'DeepSeek', color: '#3b82f6' };
    if (m.includes('glm')) return { name: 'Z.ai (GLM)', color: '#06b6d4' };
    if (m.includes('qwen')) return { name: 'Alibaba (Qwen)', color: '#f97316' };
    if (m.includes('hy4') || m.includes('hunyuan')) return { name: 'Tencent', color: '#38bdf8' };
    if (m.includes('muse')) return { name: 'Muse', color: '#ec4899' };
    if (m.includes('nemo')) return { name: 'NemoChonk', color: '#eab308' };
    if (m.includes('venus')) return { name: 'Agent-Venus', color: '#a78bfa' };
    if (m.includes('claude') || m.includes('opus') || m.includes('sonnet')) return { name: 'Anthropic', color: '#fb923c' };
    if (m.includes('gpt') || m.includes('o1') || m.includes('o3')) return { name: 'OpenAI', color: '#94a3b8' };
    return { name: 'Other', color: '#94a3b8' };
  }

  const AA_PROVIDER_MATCHERS = [
    // NemoChonk is Mistral 5, so it uses Mistral's color rather than Nemotron's.
    ['mistral', 'Mistral', /mistral|mixtral|nemochonk/i],
    ['nemotron', 'Nemotron', /nemotron/i],
    ['deepseek', 'DeepSeek', /deepseek/i],
    ['qwen', 'Qwen', /qwen/i],
    ['gemini', 'Gemini', /gemini/i],
    ['muse', 'Muse', /muse|glimmer/i],
    ['hy', 'Hy', /\bhy\d|hunyuan/i],
    ['claude', 'Claude', /claude|anthropic|\bopus\b|\bsonnet\b/i],
    ['openai', 'OpenAI', /openai|chatgpt|\bgpt\b|\bgpt[-0-9]|\bo[134]\b/i],
  ];
  function getAAProvider(e) {
    const hay = [e.model, e.label, e.backend].filter(Boolean).join(' ');
    for (const [key, name, pattern] of AA_PROVIDER_MATCHERS) {
      if (pattern.test(hay)) return { key, name, color: key === 'openai' ? 'var(--aa-openai)' : AA_PROVIDER_COLORS[key] };
    }
    return { key: 'other', name: 'Other', color: AA_PROVIDER_COLORS.other };
  }

  function aaModelParts(e) {
    const model = String(e.model || 'Unknown model');
    const effortRe = /\s*\((XHigh|High|Medium|Low|Minimal|Max|Thinking\s+(?:ON|OFF))\)/i;
    const names = {
      xhigh: 'XHigh', high: 'High', medium: 'Medium', low: 'Low', minimal: 'Minimal', max: 'Max',
      'thinking on': 'On', 'thinking off': 'Off', on: 'On', off: 'Off', default: 'Default',
    };
    const normalize = value => {
      if (!value) return 'Default';
      const key = String(value).toLowerCase().replace(/\s+/g, ' ').trim();
      return names[key] || String(value).trim();
    };
    const explicit = e.reasoning_effort || e._effort || null;
    const match = model.match(effortRe);
    const quantMatch = String(e.quantization || '').match(/\b(XHigh|High|Medium|Low)\b/i);
    const effort = normalize(explicit || (match ? match[1] : (quantMatch ? quantMatch[1] : 'Default')));
    const base = model.replace(/\s*\(Antigravity\)/gi, '').replace(effortRe, '').trim() || model;
    return { base, effort };
  }
  function effortPillHtml(e) {
    const eff = aaModelParts(e).effort;
    if (!eff || eff === 'Default') return '';
    const low = eff.toLowerCase();
    const cls = (low === 'max' || low === 'xhigh') ? 'effort-pill eff-hi' : (low === 'off' ? 'effort-pill eff-off' : 'effort-pill');
    return ' <span class="' + cls + '" title="Thinking / Reasoning Effort: ' + esc(eff) + '">Think: ' + esc(eff) + '</span>';
  }
  function fmtCapShort(mt) {
    if (mt == null || typeof mt === 'boolean') return null;
    const n = Number(mt);
    if (!isFinite(n) || n <= 0) return null;
    if (n >= 1024 && n % 1024 === 0) return (n / 1024) + 'k';
    if (n >= 1000 && n % 1000 === 0) return (n / 1000) + 'k';
    if (n >= 1024) return (n / 1024).toFixed(1) + 'k';
    return String(Math.round(n));
  }
  function isCapWarn(e) {
    const mt = e && e.max_tokens;
    if (mt == null || mt <= 0) return false;
    const cuts = Number((e.overall || {}).cutoffs || 0);
    return mt < 131072 || cuts > 0;
  }
  function capPillHtml(e) {
    const short = fmtCapShort(e && e.max_tokens);
    if (!short) return '';
    const warn = isCapWarn(e);
    const cuts = Number((e.overall || {}).cutoffs || 0);
    const tip = 'Per-turn output token cap active: ' + Number(e.max_tokens).toLocaleString('en-US') + ' tokens/turn; ' + cuts + ' cutoff(s)';
    return ' <span class="cap-pill' + (warn ? ' cap-warn' : '') + '" title="' + esc(tip) + '">Cap: ' + esc(short) + '</span>';
  }
  function aaBaseModel(e) { return aaModelParts(e).base; }
  function aaEffort(e) { return aaModelParts(e).effort; }
  function aaCompactQuant(rawQuant) {
    let quant = String(rawQuant || 'API');
    const cast = /opencast|CAST v3/i.test(quant);
    quant = quant
      .replace(/^KTQ-v1-Next[- ]/i, 'KTQ ')
      .replace(/^KTQ-v1[- ]/i, 'KTQ ')
      .replace(/^KTQ-/i, 'KTQ ')
      .replace(/^IQ2R-V4-M.*/i, 'IQ2R M')
      .replace(/^IQ6R[- ]long-mtp-stock/i, 'IQ6R stock')
      .replace(/^IQ6R[- ]opencast.*/i, 'IQ6R CAST')
      .replace(/^IQR-V4.*/i, 'IQR-V4')
      .replace(/^Pruned-IQ3R-GPTQ/i, 'IQ3R')
      .replace(/^progressive-rad/i, 'prograd')
      .replace(/\s*\(CAST v3 CV\)/i, ' CAST')
      .replace(/\s*\(stock xhigh\)/i, '')
      .replace(/\s*\(lossless\)/i, ' LF')
      .replace(/\s*\([^)]*\)/g, '')
      .replace(/\s*\+.*$/, '')
      .trim();
    if (cast && !/CAST/i.test(quant)) quant += ' CAST';
    if (quant.length > 14) quant = cast ? quant.slice(0, 8).trim() + ' CAST' : quant.slice(0, 13) + '…';
    return quant || 'API';
  }

  function aaRunLabel(e, compact) {
    const parts = aaModelParts(e);
    let base = parts.base;
    if (!compact) return base + ' · ' + parts.effort + ' · ' + String(e.quantization || 'API');
    base = base
      .replace(/^DeepSeek-V4\.1-Flash-1214/i, 'DS V4.1 1214')
      .replace(/^DeepSeek-V4\.1-Flash/i, 'DS V4.1')
      .replace(/^Muse-Glimmer-1\.5-30B/i, 'Muse 30B')
      .replace(/^NemoChonk-Flash-422B/i, 'Nemo Flash')
      .replace(/^NemoChonk-Nano-95B-A7B-Preview/i, 'Nemo 95B Prev')
      .replace(/^NemoChonk-Nano-95B-A7B-Uncensored/i, 'Nemo 95B Unc')
      .replace(/^nemochonk-nano-95b-v1-next/i, 'Nemo 95B Next')
      .replace(/^NemoChonk-Nano-95B/i, 'Nemo 95B')
      .replace(/^Qwen4-35B-A3B/i, 'Qwen4 35B')
      .replace(/^Qwen3\.8-Flash-Next/i, 'Qwen3.8 Flash')
      .replace(/^Agent-Venus-125BA6B/i, 'Agent Venus')
      .replace(/-Uncensored/gi, ' Unc')
      .replace(/-Preview/gi, ' Prev');
    const quant = aaCompactQuant(e.quantization);
    if (base.length > 18) base = base.slice(0, 17) + '…';
    const effort = parts.effort === 'Default' ? '' : ' · ' + parts.effort;
    return base + effort + ' · ' + quant;
  }

  function metricVal(e, m) {
    if (isPointsSuite && m === 'overall') {
      if (e.overall && typeof e.overall.total_points === 'number') return e.overall.total_points;
      return (e.overall.overall_score / 100) * maxPointsSuite;
    }
    if (m === 'text') return e._text_score != null ? e._text_score : e.overall.overall_score;
    if (m === 'noref') return e._noref_score != null ? e._noref_score : (e._text_score != null ? e._text_score : e.overall.overall_score);
    if (m === 'vision') return e._vision_score != null ? e._vision_score : null;
    return e.overall.overall_score;
  }

  function renderPointsHero(items, allItems) {
    if (!paretoBox) return;
    if (!items.length) {
      paretoBox.innerHTML = '<div class="empty">No visible runs selected — select runs in the Model runs panel or adjust filters.</div>';
      return;
    }
    const ptsOf = e => (e.overall && typeof e.overall.total_points === 'number')
      ? e.overall.total_points
      : ((Number((e.overall || {}).overall_score) || 0) / 100) * maxPointsSuite;
    const effOf = e => Math.max(0, Number((e.overall || {}).token_efficiency_score) || 0);
    const tokOf = e => Math.max(0, Number((e.overall || {}).mean_completion_tokens) || 0);
    const rows = items.map(e => ({
      e,
      pts: ptsOf(e),
      eff: effOf(e),
      tok: tokOf(e),
      provider: getAAProvider(e),
    })).sort((a, b) => heroSortMode === 'efficiency'
      ? ((b.eff - a.eff) || (b.pts - a.pts) || aaRunLabel(a.e, false).localeCompare(aaRunLabel(b.e, false)))
      : ((b.pts - a.pts) || (b.eff - a.eff) || aaRunLabel(a.e, false).localeCompare(aaRunLabel(b.e, false)))
    );

    const scaleSource = (allItems && allItems.length) ? allItems : items;
    const rawMaxEff = Math.max(0.5, ...scaleSource.map(effOf));
    let effMax = 5;
    if (rawMaxEff <= 1) effMax = 1;
    else if (rawMaxEff <= 2.5) effMax = 2.5;
    else if (rawMaxEff <= 5) effMax = 5;
    else if (rawMaxEff <= 10) effMax = 10;
    else effMax = Math.ceil(rawMaxEff / 5) * 5;
    const ptsMax = maxPointsSuite;

    const n = rows.length;
    const horizontalLabels = n <= 6;
    const rotAngle = n <= 10 ? -42 : (n <= 16 ? -48 : (n <= 22 ? -54 : -58));
    const rotFont = n <= 10 ? 10 : (n <= 16 ? 9 : (n <= 22 ? 8.5 : 8));
    const maxRotChars = n <= 10 ? 34 : (n <= 16 ? 30 : (n <= 22 ? 26 : 22));
    const padR = 64, top = 56, baseline = 276, plotH = baseline - top;
    const minSlot = horizontalLabels ? 150 : (n <= 22 ? 42 : 44);
    let padL = 70;
    let w = Math.max(1060, n * minSlot + padL + padR);
    let slot = (w - padL - padR) / n;
    if (!horizontalLabels) {
      const estLeftReach = maxRotChars * rotFont * 0.50 * Math.cos(Math.abs(rotAngle) * Math.PI / 180);
      padL = Math.max(70, Math.min(138, Math.ceil(estLeftReach - slot / 2 + 16)));
      w = Math.max(1060, n * minSlot + padL + padR);
      slot = (w - padL - padR) / n;
    }
    const h = horizontalLabels ? 338 : (n <= 10 ? 416 : 430);
    const wPts = Math.min(44, Math.max(9, slot * 0.25));
    const wEff = Math.min(32, Math.max(7, slot * 0.19));
    const pairGap = Math.min(9, Math.max(3, slot * 0.055));
    const pairTotal = wPts + pairGap + wEff;
    const barRx = slot >= 75 ? 3 : (slot >= 45 ? 2 : 1.5);
    const strokeEff = slot >= 55 ? 1.4 : 1.1;

    const seenProviders = new Map();
    rows.forEach(r => {
      if (!seenProviders.has(r.provider.key)) seenProviders.set(r.provider.key, r.provider);
    });

    let svg = '<svg class="v5-hero-svg" viewBox="0 0 ' + w + ' ' + h + '" style="min-width:' + Math.min(w, 680) + 'px" role="img" aria-label="Total Points and Token Efficiency comparison">';
    svg += '<defs>';
    seenProviders.forEach((prov, key) => {
      svg += '<pattern id="v5-hatch-' + esc(key) + '" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
        '<rect width="7" height="7" fill="' + prov.color + '" fill-opacity="0.16"/>' +
        '<line x1="0" y1="0" x2="0" y2="7" stroke="' + prov.color + '" stroke-width="2.1" stroke-opacity="0.58"/>' +
        '</pattern>';
    });
    svg += '</defs>';

    // Dual Y-axis titles
    svg += '<text class="v5-hero-axis-title" x="14" y="20" fill="var(--fg)">Total Points</text>' +
      '<text class="aa-axis-tick" x="14" y="33">max ' + ptsMax.toLocaleString('en-US') + '</text>' +
      '<text class="v5-hero-axis-title" x="' + (w - 14) + '" y="20" text-anchor="end" fill="var(--muted)">Token Efficiency</text>' +
      '<text class="aa-axis-tick" x="' + (w - 14) + '" y="33" text-anchor="end">higher is better</text>';

    // Shared 5-interval horizontal gridlines aligned to both axes
    const fracs = [0, 0.2, 0.4, 0.6, 0.8, 1];
    fracs.forEach(f => {
      const y = baseline - f * plotH;
      const pTick = Math.round(f * ptsMax).toLocaleString('en-US');
      const eTick = aaFormatAxisTick(f * effMax);
      if (f === 0) {
        svg += '<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (w - padR) + '" y2="' + y.toFixed(1) + '" stroke="var(--border)" stroke-width="1.3"/>';
      } else {
        svg += '<line class="aa-grid-line" x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (w - padR) + '" y2="' + y.toFixed(1) + '"/>';
      }
      svg += '<text class="aa-axis-tick" x="' + (padL - 10) + '" y="' + (y + 3).toFixed(1) + '" text-anchor="end">' + pTick + '</text>' +
        '<text class="aa-axis-tick" x="' + (w - padR + 10) + '" y="' + (y + 3).toFixed(1) + '" text-anchor="start">' + eTick + '</text>';
    });

    const ptsFont = n <= 4 ? 12 : (n <= 6 ? 11 : (n <= 9 ? 10 : (n <= 13 ? 9 : (n <= 18 ? 8 : 7.5))));
    const effFont = n <= 4 ? 11 : (n <= 6 ? 10 : (n <= 9 ? 9 : (n <= 13 ? 8 : (n <= 18 ? 7.5 : 7))));
    const lblFont = n <= 4 ? 12 : (n === 5 ? 11 : 10);
    const subFont = n <= 4 ? 10 : (n === 5 ? 9.5 : 8.5);
    const maxModelChars = Math.max(12, Math.floor((slot - 14) / (lblFont * 0.56)));
    const maxSubChars = Math.max(14, Math.floor((slot - 14) / (subFont * 0.61)));
    const valNudge = Math.max(2, Math.min(4.5, slot * 0.05));

    rows.forEach((row, i) => {
      const cx = padL + slot * i + slot / 2;
      const xPtsL = cx - pairTotal / 2;
      const xPtsC = xPtsL + wPts / 2;
      const xEffL = xPtsL + wPts + pairGap;
      const xEffC = xEffL + wEff / 2;

      const ptsClamped = Math.max(0, Math.min(ptsMax, row.pts));
      const effClamped = Math.max(0, Math.min(effMax, row.eff));
      const yPts = baseline - (ptsClamped / ptsMax) * plotH;
      const yEff = baseline - (effClamped / effMax) * plotH;
      const hPts = ptsClamped === 0 ? 1 : Math.max(2, baseline - yPts);
      const hEff = effClamped === 0 ? 1 : Math.max(2, baseline - yEff);
      const rectYPts = ptsClamped === 0 ? baseline - 1 : yPts;
      const rectYEff = effClamped === 0 ? baseline - 1 : yEff;

      const ptsTxt = n <= 8
        ? row.pts.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
        : (n <= 13 ? Math.round(row.pts).toLocaleString('en-US') : String(Math.round(row.pts)));
      const effTxt = n <= 8 ? row.eff.toFixed(2) : row.eff.toFixed(1);
      const capShort = fmtCapShort(row.e.max_tokens);
      const capWarn = isCapWarn(row.e);
      const tip = aaRunLabel(row.e, false) + ' · Total Points: ' + fmtPts(row.pts, ptsMax) +
        ' · Token Efficiency: ' + row.eff.toFixed(2) + ' · Mean Tokens: ' + fmtTok(row.tok) +
        (capShort ? (' · Token Cap: ' + capShort + '/turn') : ' · Uncapped') +
        (row.e._pareto ? ' · Pareto-optimal' : '');

      const closeY = slot < 120 && Math.abs(yPts - yEff) < (ptsFont + 6);
      const xPtsLbl = closeY ? (xPtsC - valNudge) : xPtsC;
      const xEffLbl = closeY ? (xEffC + valNudge) : xEffC;
      const valGap = n <= 9 ? 7 : 5;
      const capStripe = capShort
        ? '<rect x="' + xPtsL.toFixed(2) + '" y="' + rectYPts.toFixed(2) + '" width="' + wPts.toFixed(2) + '" height="' + Math.min(4, hPts).toFixed(2) + '" rx="1" fill="' + (capWarn ? 'var(--cap-warn-bar)' : 'var(--muted)') + '" opacity="' + (capWarn ? '0.96' : '0.62') + '"/>'
        : '';
      svg += '<g class="v5-hero-group lb-click" data-idx="' + row.e._idx + '" data-hidx="' + row.e._idx + '" role="button" tabindex="0" aria-label="' + esc(tip) + '"><title>' + esc(tip) + '</title>' +
        '<rect x="' + (cx - slot / 2).toFixed(2) + '" y="' + top + '" width="' + slot.toFixed(2) + '" height="' + (h - top) + '" fill="transparent"/>' +
        '<rect class="aa-bar-rect v5-hero-pts-bar" x="' + xPtsL.toFixed(2) + '" y="' + rectYPts.toFixed(2) + '" width="' + wPts.toFixed(2) + '" height="' + hPts.toFixed(2) + '" rx="' + barRx + '" fill="' + row.provider.color + '"/>' +
        capStripe +
        '<text class="v5-hero-val-pts" x="' + xPtsLbl.toFixed(2) + '" y="' + Math.max(44, yPts - valGap).toFixed(2) + '" style="font-size:' + ptsFont + 'px" text-anchor="middle">' + ptsTxt + '</text>' +
        '<rect x="' + xEffL.toFixed(2) + '" y="' + rectYEff.toFixed(2) + '" width="' + wEff.toFixed(2) + '" height="' + hEff.toFixed(2) + '" rx="' + barRx + '" fill="url(#v5-hatch-' + esc(row.provider.key) + ')" stroke="' + row.provider.color + '" stroke-width="' + strokeEff + '"/>' +
        '<text class="v5-hero-val-eff" x="' + xEffLbl.toFixed(2) + '" y="' + Math.max(44, yEff - valGap).toFixed(2) + '" style="font-size:' + effFont + 'px" text-anchor="middle">' + effTxt + '</text>';

      if (horizontalLabels) {
        const cleanModel = String(row.e.model || '').replace(/\s*\(Antigravity\)/gi, '').trim();
        const dispModel = cleanModel.length > maxModelChars ? cleanModel.slice(0, maxModelChars - 1) + '…' : cleanModel;
        const shortQ = aaCompactQuant(row.e.quantization);
        const tokPart = fmtTok(row.tok);
        const capExtra = capShort ? (' · Cap ' + capShort) : '';
        const paretoExtra = row.e._pareto ? ' · Pareto' : '';
        let subMeta = shortQ + ' · ' + tokPart + ' tok';
        if (subMeta.length + capExtra.length + paretoExtra.length > maxSubChars) subMeta = shortQ + ' · ' + tokPart;
        const availMeta = Math.max(8, maxSubChars - capExtra.length - paretoExtra.length);
        if (subMeta.length > availMeta) subMeta = subMeta.slice(0, availMeta - 1) + '…';
        svg += '<text class="v5-hero-lbl" x="' + cx.toFixed(2) + '" y="' + (baseline + 20) + '" style="font-size:' + lblFont + 'px" text-anchor="middle">' + esc(dispModel) + '</text>' +
          '<text class="v5-hero-sub" x="' + cx.toFixed(2) + '" y="' + (baseline + 35) + '" style="font-size:' + subFont + 'px" text-anchor="middle">' + esc(subMeta) +
          (capShort ? ' · <tspan fill="' + (capWarn ? 'var(--cap-warn)' : 'var(--muted)') + '" font-weight="650">Cap ' + esc(capShort) + '</tspan>' : '') +
          (row.e._pareto ? ' · <tspan fill="var(--pos)" font-weight="650">Pareto</tspan>' : '') + '</text>';
      } else {
        const labelY = baseline + 13;
        const capTag = capShort ? (' [' + capShort + ']') : '';
        const maxBase = Math.max(10, maxRotChars - capTag.length);
        let rotLbl = aaRunLabel(row.e, true);
        if (rotLbl.length > maxBase) rotLbl = rotLbl.slice(0, maxBase - 1) + '…';
        svg += '<text class="aa-bar-label" x="' + cx.toFixed(2) + '" y="' + labelY + '" style="font-size:' + rotFont + 'px" text-anchor="end" transform="rotate(' + rotAngle + ' ' + cx.toFixed(2) + ' ' + labelY + ')">' + esc(rotLbl) +
          (capShort ? '<tspan fill="' + (capWarn ? 'var(--cap-warn)' : 'var(--muted)') + '" font-weight="650">' + esc(capTag) + '</tspan>' : '') + '</text>';
      }
      svg += '</g>';
    });
    svg += '</svg>';

    const anyCapped = rows.some(r => !!fmtCapShort(r.e.max_tokens));
    let leg = '<div class="aa-legend">';
    leg += '<span class="aa-leg-item"><span class="aa-leg-solid"></span><strong>Total Points</strong> <span class="muted">(left, 0–' + ptsMax.toLocaleString('en-US') + ')</span></span>';
    leg += '<span class="aa-leg-item"><span class="aa-leg-hatch"></span><strong>Token Efficiency</strong> <span class="muted">(right, Score ÷ (1 + tok/1,024))</span></span>';
    if (anyCapped) {
      leg += '<span class="aa-leg-item" title="Runs with an active max_tokens per-turn limit show a top bar accent and [cap] tag (amber when <128k or cutoffs > 0)"><span class="aa-leg-cap"></span><span class="muted">Token cap active</span></span>';
    }
    leg += '<span class="aa-leg-sep" aria-hidden="true"></span>';
    seenProviders.forEach(prov => {
      leg += '<span class="aa-leg-item"><span class="aa-leg-dot" style="background:' + prov.color + '"></span>' + esc(prov.name) + '</span>';
    });
    const nFams = Math.max(1, Math.round(ptsMax / 200));
    leg += '<span class="aa-leg-hint">Click any model for all ' + nFams + ' task families</span>';
    leg += '</div>';

    paretoBox.innerHTML = leg + '<div class="v5-hero-scroll"><div class="v5-hero-plot" id="v5-hero-plot">' + svg + '</div></div>';
    const plotWrap = paretoBox.querySelector('#v5-hero-plot');
    const setHover = (hidx) => {
      if (plotWrap) plotWrap.classList.toggle('has-hover', hidx !== null);
      paretoBox.querySelectorAll('[data-hidx]').forEach(el => {
        el.classList.toggle('is-hover', hidx !== null && el.getAttribute('data-hidx') === hidx);
      });
    };
    paretoBox.querySelectorAll('[data-hidx]').forEach(el => {
      const id = el.getAttribute('data-hidx');
      el.addEventListener('mouseenter', () => setHover(id));
      el.addEventListener('mouseleave', () => setHover(null));
    });
  }

  function renderPareto(items) {
    if (!paretoBox) return;
    if (isPointsSuite) {
      const activeItems = currentView === 'aa'
        ? items.filter(e => aaSelectionIds(items).has(String(e._idx)))
        : items;
      renderPointsHero(activeItems, items);
      return;
    }
    let plotItems = items.filter(e => metricVal(e, paretoMetric) !== null);
    if (!plotItems.length) {
      paretoBox.innerHTML = '<div class="empty">No matching results for this metric.</div>';
      return;
    }
    let hiddenOutliers = 0;
    if (fZoom && fZoom.checked && plotItems.length >= 4) {
      const ys0 = plotItems.map(e => metricVal(e, paretoMetric)).sort((a, b) => a - b);
      const med = ys0[Math.floor(ys0.length / 2)];
      const cut = med - (isPointsSuite ? 0.28 * maxPointsSuite : 28);
      const kept = plotItems.filter(e => metricVal(e, paretoMetric) >= cut);
      if (kept.length >= 3 && kept.length < plotItems.length) {
        hiddenOutliers = plotItems.length - kept.length;
        plotItems = kept;
      }
    }

    const w = 1220, h = 420, padL = 66, padR = 40, padT = 24, padB = 46;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const tokOf = e => Math.max(200, Number(e.overall.mean_completion_tokens) || 200);
    const lxs = plotItems.map(e => Math.log10(tokOf(e)));
    const ys = plotItems.map(e => metricVal(e, paretoMetric));
    const minLX = Math.min(...lxs) - 0.10, maxLX = Math.max(...lxs) + 0.14;
    const yHardMax = isPointsSuite ? maxPointsSuite : 100;
    const yMinSpan = isPointsSuite ? Math.max(100, maxPointsSuite * 0.12) : 12;
    const [minY, maxY, yTicks] = niceRange(Math.min(...ys), Math.max(...ys), 0, yHardMax, 0.14, yMinSpan, 6);
    const sx = tok => padL + ((Math.log10(Math.max(200, tok)) - minLX) / Math.max(1e-6, maxLX - minLX)) * plotW;
    const sy = val => (h - padB) - ((val - minY) / Math.max(1e-6, maxY - minY)) * plotH;
    const fmtY = v => Math.abs(v - Math.round(v)) < 1e-6 ? v.toFixed(0) : v.toFixed(1);

    // Compute Pareto frontier for active metric (strictly per suite)
    const frontPts = [];
    const frontSet = new Set();
    plotItems.forEach(e => {
      const ye = metricVal(e, paretoMetric), xe = tokOf(e);
      const dom = plotItems.some(o => {
        if (o === e || o.suite !== e.suite) return false;
        const yo = metricVal(o, paretoMetric), xo = tokOf(o);
        return yo >= ye - 1e-9 && xo <= xe + 1e-9 && (yo > ye + 1e-9 || xo < xe - 1e-9);
      });
      if (!dom) {
        frontSet.add(e);
        frontPts.push([sx(xe), sy(ye), e]);
      }
    });
    frontPts.sort((a, b) => a[0] - b[0] || b[1] - a[1]);

    // Balanced Artificial-Analysis quadrants (50% visual midpoint on X & Y, never crushed to one side!)
    const midX = padL + plotW * 0.52;
    const midYpx = padT + plotH * 0.48;

    let svg = '<svg viewBox="0 0 ' + w + ' ' + h + '" class="pareto-svg" style="width:100%;height:auto;display:block" role="img" aria-label="Leaderboard Pareto Frontier">';
    // Top-left green "Most attractive quadrant" + bottom-right dimmed quadrant
    svg += '<rect x="' + padL + '" y="' + padT + '" width="' + Math.max(0, midX - padL).toFixed(1) + '" height="' + Math.max(0, midYpx - padT).toFixed(1) + '" fill="var(--aa-good-bg)"/>';
    svg += '<rect x="' + midX.toFixed(1) + '" y="' + midYpx.toFixed(1) + '" width="' + Math.max(0, (w - padR) - midX).toFixed(1) + '" height="' + Math.max(0, (h - padB) - midYpx).toFixed(1) + '" fill="var(--aa-bad-bg)"/>';

    // Y ticks & subtle grid
    yTicks.forEach(yv => {
      const yy = sy(yv);
      svg += '<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (w - padR) + '" y2="' + yy.toFixed(1) + '" stroke="var(--border)" stroke-width="1" opacity="0.55"/>';
      svg += '<text x="' + (padL - 10) + '" y="' + (yy + 4).toFixed(1) + '" font-size="11" font-family="ui-monospace,monospace" text-anchor="end" fill="var(--muted)">' + fmtY(yv) + '</text>';
    });
    // Log-scale X ticks
    const candTicks = [[250,'250'],[500,'500'],[1000,'1k'],[2000,'2k'],[3000,'3k'],[5000,'5k'],[10000,'10k'],[20000,'20k'],[30000,'30k'],[40000,'40k'],[50000,'50k'],[60000,'60k'],[80000,'80k'],[100000,'100k'],[150000,'150k']];
    let lastTickX = -999;
    candTicks.forEach(([tv, tlbl]) => {
      const lx = Math.log10(tv);
      if (lx >= minLX && lx <= maxLX) {
        const xx = sx(tv);
        if (xx - lastTickX >= 52) {
          svg += '<line x1="' + xx.toFixed(1) + '" y1="' + (h - padB) + '" x2="' + xx.toFixed(1) + '" y2="' + (h - padB + 5) + '" stroke="var(--muted)" stroke-width="1"/>';
          svg += '<text x="' + xx.toFixed(1) + '" y="' + (h - padB + 19) + '" font-size="11" font-family="ui-monospace,monospace" text-anchor="middle" fill="var(--muted)">' + tlbl + '</text>';
          lastTickX = xx;
        }
      }
    });

    // Dotted Pareto line (Artificial Analysis signature)
    if (frontPts.length >= 2) {
      const dStr = frontPts.map((p, i) => (i === 0 ? 'M' : 'L') + p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
      svg += '<path d="' + dStr + '" fill="none" stroke="var(--fg)" stroke-width="2" stroke-dasharray="2.5 5" stroke-linecap="round" opacity="0.72"/>';
    }

    // Compact, readable labels + 2D multi-candidate collision avoidance (uses free space on BOTH sides!)
    const shortLbl = e => {
      let s = String(e.model || '')
        .replace(/\s*\(Antigravity\)/i, '')
        .replace(/-A\d+B-Preview$/i, '')
        .replace(/-Uncensored$/i, '')
        .replace(/^DeepSeek-V4\.1-Flash-1214/i, 'DeepSeek-V4.1')
        .replace(/^Muse-Glimmer-1\.5-30B/i, 'Muse-30B')
        .replace(/^NemoChonk-Nano-95B(-A7B)?(-v1-next)?/i, 'NemoChonk-95B')
        .replace(/^Agent-Venus-125BA6B/i, 'Agent-Venus')
        .replace(/^Qwen4-35B-A3B/i, 'Qwen4-35B');
      const isLoc = String(e.quantization || '').toUpperCase() !== 'API';
      if (isLoc && e.quantization) {
        let q = String(e.quantization)
          .replace(/^KTQ-v1[- ]/i, '')
          .replace(/^IQ2R-V4-M.*/i, 'IQ2R-V4-M')
          .replace(/^IQ6R[- ]long-mtp-stock/i, 'IQ6R stock')
          .replace(/^IQ6R[- ]opencast.*/i, 'IQ6R CAST')
          .replace(/^progressive-rad/i, 'stock')
          .replace(/\s*\(CAST v3 CV\)/i, ' CAST')
          .replace(/\s*\(stock xhigh\)/i, ' stock');
        if (q.length > 14) q = q.slice(0, 13) + '…';
        s += ' (' + q + ')';
      }
      return s;
    };

    const placed = [];
    const boxes = [];
    // Place Pareto & higher-scoring points first so they claim the best spots!
    const ordered = plotItems.slice().sort((a, b) => (frontSet.has(b) - frontSet.has(a)) || (metricVal(b, paretoMetric) - metricVal(a, paretoMetric)));
    const clusterMedX = sx(Math.pow(10, lxs.slice().sort((a, b) => a - b)[Math.floor(lxs.length / 2)]));
    ordered.forEach(e => {
      const x = sx(tokOf(e)), y = sy(metricVal(e, paretoMetric));
      const lbl = shortLbl(e);
      const estW = lbl.length * 6.4 + 10;
      const isP = frontSet.has(e);
      // Candidate positions: prefer right if right of cluster median (and fits), else left, with vertical offsets
      const prefLeft = (x + 12 + estW > w - padR) || (x < clusterMedX - 6 && x - 12 - estW >= padL);
      const sides = prefLeft ? ['end', 'start'] : ['start', 'end'];
      const dyList = [0, -15, 15, -30, 30, -45, 45, -60, 60];
      let best = null;
      for (const dy of dyList) {
        for (const anc of sides) {
          const lx = anc === 'start' ? (x + 11) : (x - 11);
          const ly = y + 4 + dy;
          const bL = anc === 'start' ? lx : lx - estW;
          const bR = anc === 'start' ? lx + estW : lx;
          const bT = ly - 11, bB = ly + 3;
          if (bL < padL + 2 || bR > w - padR - 2 || bT < padT + 2 || bB > h - padB - 2) continue;
          const hits = boxes.some(o => !(bR < o.l - 4 || bL > o.r + 4 || bB < o.t - 2 || bT > o.b + 2));
          if (!hits) {
            best = { lx, ly, anchor: anc, box: { l: bL, r: bR, t: bT, b: bB } };
            break;
          }
        }
        if (best) break;
      }
      if (!best) {
        const anc = (x + 11 + estW <= w - padR) ? 'start' : 'end';
        const lx = anc === 'start' ? (x + 11) : (x - 11);
        const ly = Math.min(h - padB - 6, Math.max(padT + 12, y + 4));
        best = { lx, ly, anchor: anc, box: { l: anc === 'start' ? lx : lx - estW, r: anc === 'start' ? lx + estW : lx, t: ly - 11, b: ly + 3 } };
      }
      boxes.push(best.box);
      placed.push({
        e, x, y, lbl, estW, isP,
        prov: getProvider(e),
        isLoc: String(e.quantization || '').toUpperCase() !== 'API',
        anchor: best.anchor, lx: best.lx, ly: best.ly,
      });
    });

    // Draw points + labels
    const seenProviders = new Map();
    placed.forEach(p => {
      seenProviders.set(p.prov.name, p.prov.color);
      const ov = p.e.overall;
      const yVal = metricVal(p.e, paretoMetric);
      const tip = isPointsSuite
        ? (p.e.model + ' (' + p.e.quantization + ') · Points: ' + fmtPts(yVal, maxPointsSuite) + ' · ' + fmtTok(tokOf(p.e)) + ' tok · Eff ' + ov.token_efficiency_score.toFixed(2))
        : (p.e.model + ' (' + p.e.quantization + ') · ' + paretoMetric.toUpperCase() + ': ' + yVal.toFixed(2) + '% · ' + fmtTok(tokOf(p.e)) + ' tok · Eff ' + ov.token_efficiency_score.toFixed(2));
      svg += '<g class="lb-click lb-pdot" data-idx="' + p.e._idx + '" data-pidx="' + p.e._idx + '" role="button" tabindex="0"><title>' + esc(tip) + '</title>';
      if (Math.abs((p.ly - 4) - p.y) > 9) {
        svg += '<line x1="' + p.x.toFixed(1) + '" y1="' + p.y.toFixed(1) + '" x2="' + (p.lx + (p.anchor === 'end' ? 3 : -3)).toFixed(1) + '" y2="' + (p.ly - 3).toFixed(1) + '" stroke="var(--muted)" stroke-width="0.9" opacity="0.45"/>';
      }
      if (p.isLoc) {
        const sz = p.isP ? 6.2 : 5.2;
        svg += '<rect x="' + (p.x - sz).toFixed(1) + '" y="' + (p.y - sz).toFixed(1) + '" width="' + (sz * 2).toFixed(1) + '" height="' + (sz * 2).toFixed(1) + '" rx="1.5" fill="' + p.prov.color + '" stroke="var(--card)" stroke-width="1.8"/>';
      } else {
        const r = p.isP ? 6.8 : 5.6;
        svg += '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + r + '" fill="' + p.prov.color + '" stroke="var(--card)" stroke-width="1.8"/>';
      }
      svg += '<text x="' + p.lx.toFixed(1) + '" y="' + p.ly.toFixed(1) + '" font-size="11" font-weight="' + (p.isP ? '680' : '500') + '" text-anchor="' + p.anchor + '" fill="' + (p.isP ? 'var(--fg)' : 'var(--muted)') + '" paint-order="stroke" stroke="var(--card)" stroke-width="3.5" stroke-linejoin="round">' + esc(p.lbl) + '</text>';
      svg += '</g>';
    });

    // Axes & labels
    const yLbl = isPointsSuite
      ? ('Total Points (out of ' + maxPointsSuite.toLocaleString('en-US') + ' · ↑ better)')
      : (paretoMetric === 'text' ? 'Overall Score — No Vision (%)'
      : (paretoMetric === 'noref' ? 'Overall Score — Excl. Refusals (%)'
      : (paretoMetric === 'vision' ? 'Vision Score — Multimodal (%)' : 'All-Tasks Score incl. Vision (%)')));
    svg += '<line x1="' + padL + '" y1="' + (h - padB) + '" x2="' + (w - padR) + '" y2="' + (h - padB) + '" stroke="var(--border)" stroke-width="1.4"/>';
    svg += '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (h - padB) + '" stroke="var(--border)" stroke-width="1.4"/>';
    svg += '<text x="' + (padL + plotW / 2).toFixed(1) + '" y="' + (h - 8) + '" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--muted)">Mean Output Tokens per Task (Log Scale · ← More Efficient)</text>';
    svg += '<text x="16" y="' + (padT + plotH / 2).toFixed(1) + '" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--muted)" transform="rotate(-90 16 ' + (padT + plotH / 2).toFixed(1) + ')">' + esc(yLbl) + '</text>';
    svg += '</svg>';

    // Provider Legend Bar (Artificial Analysis style)
    let leg = '<div class="aa-legend">';
    if (plotItems.length < allData.length) {
      leg += '<span class="pill" style="font-weight:700">Showing ' + plotItems.length + ' of ' + allData.length + ' models</span>';
    }
    leg += '<span class="aa-leg-item"><span class="aa-leg-sq" style="background:var(--aa-good-bg);border:1px solid rgba(34,197,94,0.45)"></span>Most attractive quadrant</span>';
    leg += '<span class="aa-leg-item"><span class="aa-leg-line"></span>Pareto line</span>';
    leg += '<span class="aa-leg-item" style="color:var(--muted)">● API · ■ Local</span>';
    seenProviders.forEach((col, name) => {
      leg += '<span class="aa-leg-item"><span class="aa-leg-dot" style="background:' + col + '"></span>' + esc(name) + '</span>';
    });
    if (hiddenOutliers > 0) leg += '<span class="pill">' + hiddenOutliers + ' outlier hidden</span>';
    leg += '</div>';

    paretoBox.innerHTML = leg + '<div class="lb-pareto-plot" id="lb-pareto-plot">' + svg + '</div>';
    const plotWrap = paretoBox.querySelector('#lb-pareto-plot');
    const setHover = (pidx) => {
      if (plotWrap) plotWrap.classList.toggle('has-hover', pidx !== null);
      paretoBox.querySelectorAll('[data-pidx]').forEach(el => {
        el.classList.toggle('is-hover', pidx !== null && el.getAttribute('data-pidx') === pidx);
      });
    };
    paretoBox.querySelectorAll('[data-pidx]').forEach(el => {
      const id = el.getAttribute('data-pidx');
      el.addEventListener('mouseenter', () => setHover(id));
      el.addEventListener('mouseleave', () => setHover(null));
    });
  }

  function renderCardsView(items) {
    if (!items.length) return '<div class="chart-card"><div class="empty">No matching results.</div></div>';
    const top3 = items.slice(0, 3);
    const rest = items.slice(3);
    const podHtml = top3.map((e, idx) => {
      const ov = e.overall, oc = e._oc || {}, ci = e._config_info || {};
      const r = idx + 1;
      const cats = e.categories && typeof e.categories === 'object'
        ? Object.entries(e.categories).sort((a, b) => (b[1].n - a[1].n) || a[0].localeCompare(b[0])).slice(0, 4) : [];
      const sparks = cats.length ? '<div class="lb-pod-sparks">' + cats.map(([ck, cv]) => {
        const p = Math.max(0, Math.min(100, (cv.accuracy || 0) * 100));
        return '<div class="lb-spark"><div class="lb-spark-h"><span>' + esc(catShort(ck)) + '</span><strong>' + p.toFixed(0) + '%</strong></div>' +
          '<div class="lb-spark-t"><div class="lb-spark-f" style="width:' + p.toFixed(1) + '%"></div></div></div>';
      }).join('') + '</div>' : '';
      return '<div class="lb-pod-card p' + r + (oc.is_oc ? ' is-oc' : '') + ' lb-click" data-idx="' + e._idx + '" role="button" tabindex="0">' +
        '<div class="lb-pod-top"><span class="rank-badge rank-' + r + '">#' + r + '</span>' +
        '<div class="lb-pod-score">' + ov.overall_score.toFixed(2) + '</div></div>' +
        '<div class="lb-pod-name">' + esc(e.model) + '</div>' +
        '<div class="lb-pod-badges">' + ocBadgeHtml(e, r === 1) +
        '<span class="quant-tag">' + esc(oc.base_quant || e.quantization) + '</span>' +
        deltaHtml(e) + (e._pareto ? '<span class="pill accent">PARETO</span>' : '') + cfgBadgeHtml(ci) + '</div>' +
        sparks +
        '<div class="lb-pod-foot"><span>' + esc(fmtTok(ov.mean_completion_tokens) + ' tok · Eff ' + ov.token_efficiency_score.toFixed(2)) + '</span>' +
        '<span>' + esc(ov.cutoffs + '/' + ov.n + ' cut · ' + e.backend) + '</span></div>' +
        '</div>';
    }).join('');
    const restHtml = rest.length ? '<div class="lb-card-grid">' + rest.map((e, idx) => {
      const ov = e.overall, oc = e._oc || {}, ci = e._config_info || {};
      const r = idx + 4;
      const pct = Math.max(0, Math.min(100, ov.overall_score));
      return '<div class="lb-mcard' + (oc.is_oc ? ' is-oc' : '') + ' lb-click" data-idx="' + e._idx + '" role="button" tabindex="0">' +
        '<div class="lb-mcard-top"><div style="display:flex;align-items:center;gap:8px"><span class="rank-badge">' + r + '</span><strong style="line-height:1.2">' + esc(e.model) + '</strong></div>' +
        '<div class="lb-mcard-score">' + ov.overall_score.toFixed(2) + '</div></div>' +
        '<div class="lb-pod-badges">' + ocBadgeHtml(e) + '<span class="quant-tag">' + esc(oc.base_quant || e.quantization) + '</span>' + deltaHtml(e) + cfgBadgeHtml(ci) + '</div>' +
        '<div class="lb-sbar-bg"><div class="lb-sbar-fill' + (oc.is_oc ? ' oc' : '') + '" style="width:' + pct.toFixed(1) + '%"></div></div>' +
        '<div class="lb-pod-foot"><span>' + esc(fmtTok(ov.mean_completion_tokens) + ' tok · Eff ' + ov.token_efficiency_score.toFixed(2)) + '</span>' +
        '<span>' + esc(ov.cutoffs + '/' + ov.n + ' cut · ' + e.hardware) + '</span></div>' +
        '</div>';
    }).join('') + '</div>' : '';
    return '<div class="lb-podium">' + podHtml + '</div>' + restHtml;
  }

  function renderBarsView(items) {
    if (!items.length) return '<div class="chart-card"><div class="empty">No matching results.</div></div>';
    const maxEff = Math.max(1.0, ...items.map(e => e.overall.token_efficiency_score || 0));
    return '<div class="lb-sbars">' + items.map((e, idx) => {
      const ov = e.overall, oc = e._oc || {}, ci = e._config_info || {};
      const r = idx + 1;
      const scPct = Math.max(1.5, Math.min(100, ov.overall_score));
      const efPct = Math.max(2, Math.min(100, (ov.token_efficiency_score / maxEff) * 100));
      const rcls = r <= 3 ? (' rank-' + r) : '';
      return '<div class="lb-sbar-row' + (oc.is_oc ? ' is-oc' : '') + (e._pareto ? ' is-pareto' : '') + ' lb-click" data-idx="' + e._idx + '" role="button" tabindex="0">' +
        '<div><span class="rank-badge' + rcls + '">' + r + '</span></div>' +
        '<div class="lb-sbar-info">' +
          '<div class="lb-sbar-name"><span>' + esc(e.model) + '</span>' + ocBadgeHtml(e) + deltaHtml(e) + '</div>' +
          '<div class="lb-sbar-sub"><span class="quant-tag">' + esc(oc.base_quant || e.quantization) + '</span><span>' + esc(e.backend + ' · ' + e.hardware) + '</span></div>' +
        '</div>' +
        '<div class="lb-sbar-tracks">' +
          '<div class="lb-sbar-line"><span class="lb-sbar-lbl">Score</span><div class="lb-sbar-bg"><div class="lb-sbar-fill' + (oc.is_oc ? ' oc' : '') + '" style="width:' + scPct.toFixed(1) + '%"></div></div><span class="lb-sbar-val">' + ov.overall_score.toFixed(2) + '</span></div>' +
          '<div class="lb-sbar-line"><span class="lb-sbar-lbl">Tok-Eff</span><div class="lb-sbar-bg"><div class="lb-sbar-fill eff" style="width:' + efPct.toFixed(1) + '%"></div></div><span class="lb-sbar-val">' + ov.token_efficiency_score.toFixed(2) + '</span></div>' +
        '</div>' +
        '<div class="lb-sbar-meta">' +
          '<div><strong>' + esc(fmtTok(ov.mean_completion_tokens)) + '</strong> tok · ' + ov.cutoffs + '/' + ov.n + ' cut</div>' +
          '<div style="display:flex;gap:5px;flex-wrap:wrap;justify-content:flex-end">' + cfgBadgeHtml(ci) + (e._pareto ? '<span class="pill accent">PARETO</span>' : '') + '</div>' +
        '</div>' +
      '</div>';
    }).join('') + '</div>';
  }

  function renderMatrixView(items) {
    if (!items.length) return '<div class="chart-card"><div class="empty">No matching results.</div></div>';
    const catTotals = {};
    items.forEach(e => {
      if (e.categories && typeof e.categories === 'object') {
        Object.entries(e.categories).forEach(([k, v]) => {
          catTotals[k] = Math.max(catTotals[k] || 0, (v && v.n) || 0);
        });
      }
    });
    const catKeys = Object.keys(catTotals).sort((a, b) => (catTotals[b] - catTotals[a]) || a.localeCompare(b));
    if (!catKeys.length) return '<div class="chart-card"><div class="empty">No per-category breakdown available for these entries.</div></div>';
    const hmCls = v => v >= 0.90 ? 'hm-hi' : (v >= 0.75 ? 'hm-mid' : (v >= 0.55 ? 'hm-low' : 'hm-bad'));
    let h = '<div class="lb-matrix-wrap"><table class="lb-matrix-tbl"><thead><tr>' +
      '<th class="m-sticky">Rank · Model &amp; Quant</th><th>Overall</th><th>Tokens</th>';
    catKeys.forEach(k => { h += '<th>' + esc(catShort(k)) + '</th>'; });
    h += '</tr></thead><tbody>';
    items.forEach((e, idx) => {
      const ov = e.overall, oc = e._oc || {}, r = idx + 1;
      const rcls = r <= 3 ? (' rank-' + r) : '';
      h += '<tr class="lb-row-click' + (oc.is_oc ? ' is-oc' : '') + '" data-idx="' + e._idx + '" tabindex="0">' +
        '<td class="m-sticky"><div style="display:flex;align-items:center;gap:8px"><span class="rank-badge' + rcls + '">' + r + '</span><div>' +
        '<div style="display:flex;flex-wrap:wrap;gap:5px;align-items:center"><strong>' + esc(e.model) + '</strong>' + ocBadgeHtml(e) + '</div>' +
        '<div class="lb-model-sub"><span class="quant-tag">' + esc(oc.base_quant || e.quantization) + '</span>' + deltaHtml(e) + '</div></div></div></td>' +
        '<td><strong>' + ov.overall_score.toFixed(2) + '</strong></td>' +
        '<td class="muted">' + esc(fmtTok(ov.mean_completion_tokens)) + '</td>';
      catKeys.forEach(k => {
        const cv = e.categories && e.categories[k];
        if (cv && typeof cv.accuracy === 'number') {
          h += '<td><span class="hm-cell ' + hmCls(cv.accuracy) + '">' + (cv.accuracy * 100).toFixed(0) + '%</span></td>';
        } else {
          h += '<td><span class="hm-na">—</span></td>';
        }
      });
      h += '</tr>';
    });
    h += '</tbody></table></div>';
    return h;
  }

  function aaHumanize(key) {
    return String(key).replace(/^cal_/, 'Cal · ').replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  }

  function aaBenchmarks(items) {
    const benchmarks = [{
      key: '__overall__', kind: 'overall', group: 'Overall',
      label: isPointsSuite ? 'Total Points' : (hasVisionSuite ? 'Overall (No Vision)' : 'Overall Score'),
      featured: isPointsSuite,
    }];
    const hasTokenEfficiency = items.some(e => {
      const value = (e.overall || {}).token_efficiency_score;
      return typeof value === 'number' && isFinite(value) && value >= 0;
    });
    if (hasTokenEfficiency) benchmarks.push({
      key: '__token_efficiency__', kind: 'efficiency', group: 'Overall',
      label: 'Token Efficiency',
    });
    const hasKernelSpeedup = items.some(e => {
      const value = (e.overall || {}).mean_kernel_speedup;
      return typeof value === 'number' && isFinite(value) && value >= 0;
    });
    if (isPointsSuite) {
      // Clean aggregate Benchmark Bars for continuous-quality optimization suites: NO per-task chart clutter!
      const catOrder = [
        'llm_kernels', 'ml_opt', 'algorithms', 'compilers', 'systems',
        'databases', 'physics_control', 'decision_reasoning', 'agentic_planning', 'retrieval_infra',
      ];
      const catKeys = new Set();
      items.forEach(e => Object.keys(e.categories || {}).forEach(k => catKeys.add(k)));
      const orderedCats = Array.from(catKeys).sort((a, b) => {
        const ia = catOrder.indexOf(a), ib = catOrder.indexOf(b);
        return ((ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib)) || a.localeCompare(b);
      });
      const pairKernelInCats = orderedCats.length % 2 === 1;
      orderedCats.forEach(key => {
        const catN = Math.max(1, ...items.map(e => Number(((e.categories || {})[key] || {}).n || 0))) || 2;
        const maxPts = Math.max(100, ...items.map(e => Number(((e.categories || {})[key] || {}).max_points || (catN * 100))));
        benchmarks.push({
          key, kind: 'category', group: 'Categories', label: catShort(key), maxPts, catN,
        });
        if (pairKernelInCats && key === 'llm_kernels' && hasKernelSpeedup) {
          benchmarks.push({
            key: '__kernel_speedup__', kind: 'kernel', group: 'Categories',
            label: 'SIMD Kernel Speedup',
          });
        }
      });
      if (hasKernelSpeedup && !(pairKernelInCats && orderedCats.includes('llm_kernels'))) {
        benchmarks.push({
          key: '__kernel_speedup__', kind: 'kernel', group: pairKernelInCats ? 'Categories' : 'Overall',
          label: 'SIMD Kernel Speedup',
        });
      }
      const langNames = { cpp: 'C++20', python: 'Python', rust: 'Rust', go: 'Go', typescript: 'TypeScript', sql: 'SQL' };
      const langOrder = ['cpp', 'python', 'rust', 'go', 'typescript', 'sql'];
      const langKeys = new Set();
      items.forEach(e => Object.keys(e.languages || {}).forEach(k => langKeys.add(k)));
      Array.from(langKeys).sort((a, b) => {
        const ia = langOrder.indexOf(a), ib = langOrder.indexOf(b);
        return ((ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib)) || a.localeCompare(b);
      }).forEach(key => {
        benchmarks.push({
          key: 'lang:' + key, langKey: key, kind: 'language', group: 'Languages',
          label: langNames[key] || key, maxPts: 100,
        });
      });
      return benchmarks;
    }
    if (hasKernelSpeedup) benchmarks.push({
      key: '__kernel_speedup__', kind: 'kernel', group: 'ML & Kernels',
      label: 'SIMD Kernel Speedup',
    });
    const domainKeys = new Set();
    items.forEach(e => Object.keys(e.domains || {}).forEach(k => domainKeys.add(k)));
    const groupOrder = ['Coding', 'ML & Kernels', 'Math & Science', 'Reasoning', 'Tools & Agents', 'Language & Grounding', 'Multimodal', 'Safety', 'Other'];
    if (domainKeys.size) {
      Array.from(domainKeys).sort((a, b) => {
        const am = AA_DOMAIN_META[a] || {}, bm = AA_DOMAIN_META[b] || {};
        return (groupOrder.indexOf(am.group) - groupOrder.indexOf(bm.group)) ||
          String(am.label || a).localeCompare(String(bm.label || b));
      }).forEach(key => {
        const meta = AA_DOMAIN_META[key] || {};
        benchmarks.push({
          key, kind: 'domain', group: meta.group || 'Other',
          label: meta.label || aaHumanize(key),
        });
      });
    } else {
      const categoryKeys = new Set();
      items.forEach(e => Object.keys(e.categories || {}).forEach(k => categoryKeys.add(k)));
      Array.from(categoryKeys).sort().forEach(key => benchmarks.push({
        key, kind: 'category', group: 'Categories', label: catShort(key),
      }));
    }
    return benchmarks;
  }

  function aaValue(e, bench) {
    let raw, n;
    if (bench.kind === 'kernel') {
      raw = (e.overall || {}).mean_kernel_speedup;
      n = null;
    } else if (bench.kind === 'efficiency') {
      raw = (e.overall || {}).token_efficiency_score;
      n = null;
    } else if (bench.kind === 'overall') {
      if (isPointsSuite) {
        raw = (e.overall && typeof e.overall.total_points === 'number') ? e.overall.total_points : (e.overall.overall_score / 100) * maxPointsSuite;
      } else {
        raw = hasVisionSuite && e._text_score != null ? e._text_score : e.overall.overall_score;
      }
      n = e.overall.n;
    } else if (bench.kind === 'language') {
      const metric = (e.languages || {})[bench.langKey];
      raw = metric && metric.mean_points != null ? metric.mean_points : (metric && metric.accuracy != null ? metric.accuracy * 100 : null);
      n = metric && metric.n;
    } else if (bench.kind === 'category' && isPointsSuite) {
      const metric = (e.categories || {})[bench.key];
      raw = metric && typeof metric.total_points === 'number'
        ? metric.total_points
        : (metric && metric.mean_points != null ? metric.mean_points * (metric.n || 4) : null);
      n = metric && metric.n;
    } else {
      const source = bench.kind === 'domain' ? (e.domains || {}) : (e.categories || {});
      const metric = source[bench.key];
      raw = metric && metric.mean_points != null ? metric.mean_points : (metric && metric.accuracy != null ? metric.accuracy * 100 : null);
      n = metric && metric.n;
    }
    if (raw == null || !isFinite(Number(raw)) || ((bench.kind === 'kernel' || bench.kind === 'efficiency') && Number(raw) < 0)) {
      return { value: null, n: null };
    }
    return { value: Number(raw), n: Number(n) || null };
  }

  function aaFormatValue(value) {
    return Number(value).toFixed(1);
  }

  function aaFormatAxisTick(value) {
    return String(Number(aaFormatValue(value)));
  }

  function aaAbsoluteScaleMax(items, bench) {
    const values = items.map(e => aaValue(e, bench).value).filter(value => value != null && isFinite(value));
    const maxValue = values.length ? values.reduce((max, value) => Math.max(max, value), 0) : 0;
    if (maxValue <= 1) return 1;
    const step = maxValue <= 5 ? 1 : (maxValue <= 20 ? 5 : 10);
    return Math.ceil(maxValue / step) * step;
  }

  function aaOverallScore(e) {
    const raw = hasVisionSuite && e._text_score != null ? e._text_score : (e.overall || {}).overall_score;
    return typeof raw === 'number' && isFinite(raw) ? raw : -Infinity;
  }

  function aaBestRunIds(items) {
    const best = new Map();
    items.forEach(e => {
      const base = aaBaseModel(e);
      const current = best.get(base);
      if (!current || aaOverallScore(e) > aaOverallScore(current) ||
          (aaOverallScore(e) === aaOverallScore(current) && e._idx < current._idx)) {
        best.set(base, e);
      }
    });
    if (isPointsSuite && best.size < 3 && items.length <= 12) {
      return new Set(items.map(e => String(e._idx)));
    }
    return new Set(Array.from(best.values()).map(e => String(e._idx)));
  }

  function aaSelectionIds(items) {
    if (aaSelectionMode === 'all') return new Set(items.map(e => String(e._idx)));
    if (aaSelectionMode === 'none') return new Set();
    if (aaSelectionMode === 'best') return aaBestRunIds(items);
    return new Set(items.filter(e => !aaHiddenRuns.has(String(e._idx))).map(e => String(e._idx)));
  }

  function aaMaterializeSelection() {
    const visible = aaSelectionIds(aaCurrentItems);
    aaHiddenRuns.clear();
    aaCurrentItems.forEach(e => {
      if (!visible.has(String(e._idx))) aaHiddenRuns.add(String(e._idx));
    });
    aaSelectionMode = 'custom';
  }

  function aaBenchSubtitle(bench, items) {
    if (bench.kind === 'efficiency') return 'Score ÷ (1 + mean tokens / 1,024) · higher is better';
    if (bench.kind === 'kernel') return 'Absolute mean C++20 SIMD A/B result';
    if (isPointsSuite) {
      if (bench.kind === 'overall') return 'Sum of continuous 0–100 task points (max ' + maxPointsSuite.toLocaleString('en-US') + ')';
      if (bench.kind === 'category') return 'Category points (max ' + (bench.maxPts || 200) + ' pts · ' + (bench.catN || Math.round((bench.maxPts || 200) / 100)) + ' tasks)';
      if (bench.kind === 'language') return 'Mean continuous score across ' + bench.label + ' tasks (0–100 pts)';
      return (bench.kind === 'category' ? 'Category' : bench.group) + ' · continuous 0–100 pts';
    }
    if (bench.kind === 'overall') return 'Strict accuracy' + (hasVisionSuite ? ' · vision excluded' : '');
    return (bench.kind === 'category' ? 'Category' : bench.group) + ' · strict accuracy';
  }

  function aaBenchmarkSummary(bench) {
    const meta = AA_DOMAIN_META[bench.key] || {};
    if (isPointsSuite && bench.kind === 'overall') {
      const nTasks = Math.max(1, Math.round(maxPointsSuite / 100));
      const nFams = Math.max(1, Math.round(nTasks / 2));
      return {
        description: 'Sum of continuous 0–100 quality points across all ' + nTasks + ' optimization tasks in this suite. Click any bar to inspect all ' + nFams + ' individual task families.',
        metric: 'Total Points (max ' + maxPointsSuite.toLocaleString('en-US') + ')',
        scoring: 'Each task scores 0.0–100.0 points above its deterministic starter baseline (0.0 on failure/timeout/cutoff). Higher is better.',
      };
    }
    if (isPointsSuite && bench.kind === 'category') {
      const catDescs = {
        llm_kernels: 'C++20 LLM inference kernels: Causal RoPE FlashAttention, Sliding-Window + Sink GQA, and Group-32 INT4 SwiGLU GEMV.',
        ml_opt: 'Hardware-independent ML optimization: Ultra-low-bit outlier-aware LLM weight quantization (<=2.875/2.375 bpw) and Scientific ML discovery.',
        algorithms: 'NP-hard combinatorial & graph optimization: Tight-window VRPTW, 2-Node MoE GPU placement, safe-Rust Max-3SAT & Spin-Glass Min-Bisection.',
        compilers: 'Exact compiler optimization: Deterministic Register-IR cycle superoptimization (Python) and weighted Expression/Let/If AST optimization (TypeScript).',
        systems: 'Systems engineering: Pure-Python lossless compression (no zlib) and Go discrete-event LLM continuous-batching & LRU prefix-cache scheduling.',
        databases: 'SQLite query plan & partial/covering composite index optimization measured deterministically by VM instructions across 20 unseen parameterized queries.',
        physics_control: 'Deterministic numerical physics & optimal control: 2D powered rocket soft-landing trajectory optimization and 1D nonlinear reaction-diffusion heat PDE boundary control.',
        decision_reasoning: 'Probabilistic calibration & Bayesian decision theory: causal online Markov regime-switching log-loss forecasting and cost-budgeted adaptive Bayesian experiment design.',
        agentic_planning: 'Deterministic multi-step operations planning: multi-region cloud incident autoscaler/router and perishable multi-echelon supply-chain dispatch under demand shocks.',
        retrieval_infra: 'Safe-Rust byte-budgeted and probe-budgeted retrieval indexes: compact dense vector ANN (Recall@10) and hybrid dense+BM25 retrieval (NDCG@10).',
      };
      const nTasks = bench.catN || Math.round((bench.maxPts || 200) / 100);
      return {
        description: catDescs[bench.key] || ('Aggregates continuous 0–100 task points for ' + bench.label + '.'),
        metric: 'Category Total Points (max ' + (bench.maxPts || 200) + ' pts)',
        scoring: 'Sum of continuous 0–100 scores across the ' + nTasks + ' tasks in this category. Click any bar to see individual tasks.',
      };
    }
    if (isPointsSuite && bench.kind === 'language') {
      return {
        description: 'Mean continuous quality score (0–100 pts) across all tasks implemented in ' + bench.label + '.',
        metric: 'Mean Points · 0–100',
        scoring: 'Average continuous 0–100 score across every ' + bench.label + ' task in the suite. Higher is better.',
      };
    }
    if (bench.kind === 'overall') {
      return {
        description: hasVisionSuite
          ? 'Compares text-only overall performance across the suite, excluding multimodal tasks from both passed and total counts.'
          : 'Compares overall task performance across every domain in the submitted suite.',
        metric: 'Overall score · percent',
        scoring: 'Strictly passing tasks ÷ total tasks × 100. Higher is better.' + (hasVisionSuite ? ' Vision tasks are excluded when a text-only score is available.' : ''),
      };
    }
    if (bench.kind === 'efficiency') {
      return {
        description: 'Balances the submission’s overall accuracy against completion length, rewarding correct answers that use fewer generated tokens.',
        metric: 'Token-efficiency score · points',
        scoring: 'Overall score ÷ (1 + mean completion tokens / 1,024). Higher is better; zero accuracy always scores zero.',
      };
    }
    if (bench.kind === 'kernel') {
      return {
        description: 'Measures optimized kernel execution speed relative to each task’s supplied baseline using recorded A/B performance results.',
        metric: 'Mean kernel speedup · ×',
        scoring: 'Arithmetic mean of valid per-task speedups. Higher is better; 1× matches the baseline and runs without measurements are omitted.',
      };
    }
    const strictScoring = 'Strictly passing tasks ÷ total tasks × 100. Higher is better; diagnostic or partial credit does not replace the strict grade.';
    if (bench.kind === 'category') {
      return {
        description: 'Aggregates results for the ' + bench.label + ' category across the submitted task families.',
        metric: 'Strict accuracy · percent',
        scoring: strictScoring,
      };
    }
    return {
      description: meta.description || ('Evaluates ' + bench.label + ' tasks with the suite’s strict grader in the ' + bench.group + ' category.'),
      metric: 'Strict accuracy · percent',
      scoring: strictScoring,
      task: bench.key,
    };
  }

  function aaChartRows(items, bench) {
    return items.map(e => {
      const metric = aaValue(e, bench);
      return { e, value: metric.value, n: metric.n };
    }).filter(row => row.value != null).sort((a, b) =>
      (b.value - a.value) ||
      (b.e.overall.overall_score - a.e.overall.overall_score) ||
      aaRunLabel(a.e, false).localeCompare(aaRunLabel(b.e, false)) ||
      (a.e._idx - b.e._idx)
    );
  }

  function renderAAChart(bench, items, allItems) {
    const rows = aaChartRows(items, bench);
    const expandButton = rows.length ? '<button type="button" class="aa-chart-expand" data-aa-expand="' + esc(bench.key) + '" aria-haspopup="dialog" aria-controls="lb-detail-dialog" aria-label="Expand chart: ' + esc(bench.label) + '" title="Expand chart" hidden>' +
      '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M7 3H3v4M13 3h4v4M7 17H3v-4M13 17h4v-4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button>' : '';
    const head = '<div class="aa-chart-head"><h4 class="aa-chart-title">' +
      '<button type="button" class="aa-chart-title-btn" data-aa-bench="' + esc(bench.key) + '" aria-haspopup="dialog" aria-controls="lb-detail-dialog" aria-label="View summary: ' + esc(bench.label) + '">' +
      '<span class="aa-chart-title-label">' + esc(bench.label) + '</span><span class="aa-chart-title-icon" aria-hidden="true">i</span></button></h4>' +
      '<p class="aa-chart-sub">' + esc(aaBenchSubtitle(bench, allItems || items)) + '</p>' + expandButton + '</div>';
    if (!rows.length) {
      return '<section class="aa-chart-card">' + head + '<div class="aa-chart-empty">No visible runs for this benchmark.</div></section>';
    }
    const left = 72, right = 16, top = 40, baseline = 220, plotH = 180;
    // Keep absolute-metric scales stable across run toggles within active filters.
    const hasAbsoluteScale = bench.kind === 'kernel' || bench.kind === 'efficiency';
    const scaleMax = hasAbsoluteScale ? aaAbsoluteScaleMax(allItems || items, bench) : 100;
    const effScaleMax = isPointsSuite
      ? (bench.kind === 'overall' ? maxPointsSuite : (bench.kind === 'category' ? (bench.maxPts || 400) : scaleMax))
      : scaleMax;
    const unit = bench.kind === 'kernel' ? '×' : (bench.kind === 'efficiency' ? ' pts' : '%');
    const unitLabel = unit.trim();
    const effUnit = (isPointsSuite && bench.kind !== 'kernel') ? ' pts' : unit;
    const effUnitLabel = isPointsSuite ? effUnit.trim() : unitLabel;
    const fractions = scaleMax % 2 === 0 ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1];
    const effFractions = effScaleMax % 2 === 0 ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1];
    const ticks = effFractions.map(fraction => fraction * effScaleMax);
    // Scale bar width and label/value typography smoothly as run count grows.
    const nRows = rows.length;
    const minSlot = 26, w = Math.max(480, rows.length * minSlot + left + right), h = 390;
    const slot = (w - left - right) / nRows;
    const barW = Math.min(22, Math.max(6, slot * 0.60));
    const valFont = nRows <= 8 ? 9.5 : (nRows <= 14 ? 8.5 : (nRows <= 22 ? 7.5 : 7));
    const lblFont = nRows <= 8 ? 10 : (nRows <= 14 ? 9 : (nRows <= 22 ? 8 : 7.5));
    const maxLblChars = nRows <= 10 ? 32 : (nRows <= 18 ? 27 : 23);
    let svg = '<svg class="aa-chart-svg" viewBox="0 0 ' + w + ' ' + h + '" style="min-width:' + w + 'px" role="img" aria-label="' + esc(bench.label + ', sorted best to worst') + '">';
    svg += '<text class="aa-chart-unit" x="16" y="18">' + effUnitLabel + '</text>';
    ticks.forEach(tick => {
      const y = baseline - (tick / effScaleMax) * plotH;
      svg += '<line class="aa-grid-line" x1="16" y1="' + y + '" x2="' + (w - 16) + '" y2="' + y + '"/>' +
        '<text class="aa-axis-tick" x="62" y="' + (y + 3) + '" text-anchor="end">' + aaFormatAxisTick(tick) + '</text>';
    });
    rows.forEach((row, i) => {
      const x = left + slot * i + slot / 2;
      const displayValue = Number(aaFormatValue(row.value));
      const value = Math.max(0, Math.min(scaleMax, displayValue));
      const plotVal = Math.max(0, Math.min(effScaleMax, displayValue));
      const y = baseline - (plotVal / effScaleMax) * plotH;
      // Rounded geometry keeps labels 8px above their bars and equal values aligned.
      const valueY = Math.max(14, y - 8);
      const rectY = plotVal === 0 ? baseline - 1 : y;
      const rectH = plotVal === 0 ? 1 : Math.max(2, baseline - y);
      const provider = getAAProvider(row.e);
      const capShort = fmtCapShort(row.e.max_tokens);
      const capWarn = isCapWarn(row.e);
      const tipVal = isPointsSuite ? (aaFormatValue(row.value) + effUnit) : (aaFormatValue(row.value) + unit);
      const tip = aaRunLabel(row.e, false) + ' · ' + bench.label + ': ' + tipVal +
        (capShort ? (' · Cap: ' + capShort + '/turn') : ' · Uncapped') + (row.n ? ' · n=' + row.n : '');
      const barTxt = (isPointsSuite && (bench.kind === 'overall' || bench.kind === 'category')) ? String(Math.round(displayValue)) : displayValue.toFixed(1);
      const labelY = baseline + 13;
      const capTag = capShort ? (' [' + capShort + ']') : '';
      const maxBase = Math.max(10, maxLblChars - capTag.length);
      let runLbl = aaRunLabel(row.e, true);
      if (runLbl.length > maxBase) runLbl = runLbl.slice(0, maxBase - 1) + '…';
      const capStripe = capShort
        ? '<rect x="' + (x - barW / 2).toFixed(2) + '" y="' + rectY.toFixed(2) + '" width="' + barW.toFixed(2) + '" height="' + Math.min(3.5, rectH).toFixed(2) + '" rx="1" fill="' + (capWarn ? 'var(--cap-warn-bar)' : 'var(--muted)') + '" opacity="' + (capWarn ? '0.96' : '0.6') + '"/>'
        : '';
      svg += '<g class="aa-bar lb-click" data-idx="' + row.e._idx + '" role="button" tabindex="0" aria-label="' + esc(tip) + '"><title>' + esc(tip) + '</title>' +
        '<rect x="' + (x - slot / 2) + '" y="' + top + '" width="' + slot + '" height="' + (baseline - top + 8) + '" fill="transparent"/>' +
        '<rect class="aa-bar-rect" x="' + (x - barW / 2).toFixed(2) + '" y="' + rectY.toFixed(2) + '" width="' + barW.toFixed(2) + '" height="' + rectH.toFixed(2) + '" rx="2" fill="' + provider.color + '"/>' +
        capStripe +
        '<text class="aa-bar-value" x="' + x.toFixed(2) + '" y="' + valueY.toFixed(2) + '" style="font-size:' + valFont + 'px" text-anchor="middle">' + barTxt + '</text>' +
        '<text class="aa-bar-label" x="' + x.toFixed(2) + '" y="' + labelY + '" style="font-size:' + lblFont + 'px" text-anchor="end" transform="rotate(-60 ' + x.toFixed(2) + ' ' + labelY + ')">' + esc(runLbl) +
        (capShort ? '<tspan fill="' + (capWarn ? 'var(--cap-warn)' : 'var(--muted)') + '" font-weight="650">' + esc(capTag) + '</tspan>' : '') + '</text></g>';
    });
    svg += '</svg>';
    return '<section class="aa-chart-card' + (bench.featured ? ' aa-chart-featured' : '') + '">' + head + '<div class="aa-chart-scroll">' + svg + '</div></section>';
  }

  function renderAARunGroups(items, selectedIds) {
    const selected = selectedIds || aaSelectionIds(items);
    const term = aaRunSearch.trim().toLowerCase();
    const matches = items.filter(e => !term || [aaRunLabel(e, false), e.backend, e.label].filter(Boolean).join(' ').toLowerCase().includes(term));
    if (!matches.length) return '<div class="aa-run-empty">No runs match this search.</div>';
    const groups = new Map();
    matches.forEach(e => {
      const base = aaBaseModel(e);
      if (!groups.has(base)) groups.set(base, []);
      groups.get(base).push(e);
    });
    const effortOrder = { XHigh: 0, High: 1, Medium: 2, Low: 3, On: 4, Off: 5, Max: 6, Default: 7 };
    return Array.from(groups.entries()).sort((a, b) => a[0].localeCompare(b[0])).map(([base, runs]) => {
      runs.sort((a, b) =>
        ((effortOrder[aaEffort(a)] ?? 99) - (effortOrder[aaEffort(b)] ?? 99)) ||
        String(a.quantization || '').localeCompare(String(b.quantization || '')) ||
        (a._idx - b._idx)
      );
      const provider = getAAProvider(runs[0]);
      const visible = runs.filter(e => selected.has(String(e._idx))).length;
      const allVisible = visible === runs.length;
      const partial = visible > 0 && !allVisible;
      let html = '<section class="aa-model-group"><label class="aa-model-head">' +
        '<input type="checkbox" data-aa-model="' + esc(base) + '" data-aa-partial="' + (partial ? '1' : '0') + '"' + (allVisible ? ' checked' : '') + ' aria-label="Toggle all ' + esc(base) + ' runs">' +
        '<span class="aa-provider-dot" style="background:' + provider.color + '"></span>' +
        '<span class="aa-model-name">' + esc(base) + '</span><span class="aa-model-count">' + runs.length + '</span></label>' +
        '<div class="aa-run-children">';
      html += runs.map(e => {
        const id = String(e._idx);
        const checked = selected.has(id);
        const secondary = String(e.backend || '') + ' · ' + String(e.label || '');
        return '<label class="aa-run-item"><input type="checkbox" data-aa-run="' + id + '"' + (checked ? ' checked' : '') + ' aria-label="' + esc(aaRunLabel(e, false)) + '">' +
          '<span class="aa-run-copy"><span class="aa-run-primary">' + esc(aaEffort(e) + ' · ' + String(e.quantization || 'API')) + capPillHtml(e) + '</span>' +
          '<span class="aa-run-secondary" title="' + esc(secondary) + '">' + esc(secondary) + '</span></span></label>';
      }).join('');
      return html + '</div></section>';
    }).join('');
  }

  function renderAAView(items) {
    const oldList = dynPanel && dynPanel.querySelector('#aa-run-list');
    if (oldList) aaRunListScroll = oldList.scrollTop;
    aaCurrentItems = items.slice();
    if (!items.length) return '<div class="chart-card"><div class="empty">No matching results.</div></div>';
    const benchmarks = aaBenchmarks(items);
    const groups = isPointsSuite ? [] : ['Overall'];
    benchmarks.forEach(b => { if (!groups.includes(b.group)) groups.push(b.group); });
    if (isPointsSuite) {
      const v5Order = ['Categories', 'Languages', 'Overall'];
      groups.sort((a, b) => ((v5Order.indexOf(a) < 0 ? 99 : v5Order.indexOf(a)) - (v5Order.indexOf(b) < 0 ? 99 : v5Order.indexOf(b))));
      if (!groups.includes(aaActiveGroup)) aaActiveGroup = groups[0] || 'Categories';
    } else if (!groups.includes(aaActiveGroup)) {
      aaActiveGroup = 'All';
    }
    const visibleBenchmarks = aaActiveGroup === 'All'
      ? benchmarks
      : benchmarks.filter(b => b.group === aaActiveGroup);
    const selectedIds = aaSelectionIds(items);
    const visibleItems = items.filter(e => selectedIds.has(String(e._idx)));
    const pillGroups = isPointsSuite ? groups : ['All'].concat(groups);
    const pills = pillGroups.map(group =>
      '<button type="button" class="aa-group-pill' + (aaActiveGroup === group ? ' active' : '') + '" data-aa-group="' + esc(group) + '" aria-pressed="' + (aaActiveGroup === group ? 'true' : 'false') + '">' + esc(group) + '</button>'
    ).join('');
    const charts = visibleBenchmarks.map(b => renderAAChart(b, visibleItems, items)).join('');
    return '<div class="aa-eval-view">' +
      '<div class="aa-eval-head"><div><h3>Evaluations</h3>' +
      (isPointsSuite ? '<p class="aa-eval-sub">Category &amp; language breakdowns · click any bar for all ' + Math.max(1, Math.round(maxPointsSuite / 200)) + ' task families</p>' : '<p class="aa-eval-sub">Best overall run per model by default</p>') +
      '</div>' +
      '<span class="aa-eval-count">' + visibleBenchmarks.length + ' of ' + benchmarks.length + ' charts</span></div>' +
      '<div class="aa-group-pills" role="group" aria-label="Filter evaluations">' + pills + '</div>' +
      '<div class="aa-eval-layout"><div class="aa-chart-grid">' + charts + '</div>' +
      '<aside class="aa-run-panel" aria-label="Run visibility">' +
      '<div class="aa-run-head"><h3>Model runs</h3><span class="aa-run-count" id="aa-run-count">' + visibleItems.length + ' of ' + items.length + ' runs</span></div>' +
      '<div class="aa-search-wrap"><svg class="aa-search-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5" stroke="currentColor" stroke-width="1.5"/><path d="m13 13 4 4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>' +
      '<input type="search" class="aa-run-search" id="aa-run-search" placeholder="Search runs…" value="' + esc(aaRunSearch) + '" aria-label="Search model runs"></div>' +
      '<div class="aa-run-list" id="aa-run-list">' + renderAARunGroups(items, selectedIds) + '</div>' +
      '<div class="aa-run-actions"><button type="button" class="aa-run-action" data-aa-action="clear">Clear</button>' +
      '<button type="button" class="aa-run-action" data-aa-action="all">Select all</button>' +
      '<button type="button" class="aa-run-action" data-aa-action="reset" title="Show only the highest-overall-scoring run per model">Reset</button></div>' +
      '</aside></div></div>';
  }

  function syncAAChartExpanders() {
    if (!dynPanel || currentView !== 'aa') return;
    dynPanel.querySelectorAll('.aa-chart-card').forEach(card => {
      const scroller = card.querySelector('.aa-chart-scroll');
      const button = card.querySelector('[data-aa-expand]');
      if (!scroller || !button) return;
      const overflows = scroller.scrollWidth > scroller.clientWidth;
      button.hidden = !overflows;
      card.classList.toggle('aa-has-overflow', overflows);
    });
  }

  function syncAAView() {
    if (!dynPanel) return;
    dynPanel.querySelectorAll('[data-aa-model]').forEach(box => {
      box.indeterminate = box.dataset.aaPartial === '1';
    });
    const list = dynPanel.querySelector('#aa-run-list');
    if (list) list.scrollTop = aaRunListScroll;
    syncAAChartExpanders();
  }
  window.addEventListener('resize', syncAAChartExpanders);

  function updateAARunSidebar() {
    if (!dynPanel) return;
    const list = dynPanel.querySelector('#aa-run-list');
    if (!list) return;
    aaRunListScroll = list.scrollTop;
    const selectedIds = aaSelectionIds(aaCurrentItems);
    list.innerHTML = renderAARunGroups(aaCurrentItems, selectedIds);
    const count = dynPanel.querySelector('#aa-run-count');
    if (count) {
      count.textContent = selectedIds.size + ' of ' + aaCurrentItems.length + ' runs';
    }
    syncAAView();
  }

  if (dynPanel) {
    dynPanel.addEventListener('change', ev => {
      const run = ev.target.closest('[data-aa-run]');
      if (run) {
        aaMaterializeSelection();
        const id = String(run.dataset.aaRun);
        if (run.checked) aaHiddenRuns.delete(id); else aaHiddenRuns.add(id);
        apply();
        return;
      }
      const model = ev.target.closest('[data-aa-model]');
      if (model) {
        aaMaterializeSelection();
        const base = model.dataset.aaModel;
        aaCurrentItems.filter(e => aaBaseModel(e) === base).forEach(e => {
          const id = String(e._idx);
          if (model.checked) aaHiddenRuns.delete(id); else aaHiddenRuns.add(id);
        });
        apply();
      }
    });
    dynPanel.addEventListener('click', ev => {
      const expandButton = ev.target.closest('[data-aa-expand]');
      if (expandButton) {
        openAAChartDetail(expandButton);
        return;
      }
      const benchButton = ev.target.closest('[data-aa-bench]');
      if (benchButton) {
        openAABenchmarkDetail(benchButton.dataset.aaBench, benchButton);
        return;
      }
      const group = ev.target.closest('[data-aa-group]');
      if (group) {
        aaActiveGroup = group.dataset.aaGroup || 'All';
        apply();
        return;
      }
      const action = ev.target.closest('[data-aa-action]');
      if (!action) return;
      if (action.dataset.aaAction === 'clear') {
        aaSelectionMode = 'none';
        aaHiddenRuns.clear();
      } else if (action.dataset.aaAction === 'all') {
        aaSelectionMode = 'all';
        aaHiddenRuns.clear();
      } else if (action.dataset.aaAction === 'reset') {
        aaSelectionMode = 'best';
        aaHiddenRuns.clear();
        aaRunSearch = '';
        aaActiveGroup = isPointsSuite ? 'Categories' : 'All';
      }
      apply();
    });
    dynPanel.addEventListener('input', ev => {
      if (ev.target && ev.target.id === 'aa-run-search') {
        aaRunSearch = ev.target.value;
        updateAARunSidebar();
      }
    });
  }

  function setView(v) {
    if (!VALID_VIEWS.includes(v)) return;
    currentView = v;
    try { localStorage.setItem('oc_lb_view', v); } catch (e) {}
    viewBtns.forEach(b => {
      const active = b.dataset.view === v;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    apply();
  }
  viewBtns.forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
  scopeBtns.forEach(b => b.addEventListener('click', () => {
    currentScope = b.dataset.scope || 'all';
    scopeBtns.forEach(x => x.classList.toggle('active', (x.dataset.scope || 'all') === currentScope));
    apply();
  }));
  metricBtns.forEach(b => b.addEventListener('click', () => {
    paretoMetric = b.dataset.metric || 'overall';
    metricBtns.forEach(x => x.classList.toggle('active', x === b));
    apply();
  }));
  heroSortBtns.forEach(b => b.addEventListener('click', () => {
    heroSortMode = b.dataset.heroSort || 'points';
    heroSortBtns.forEach(x => x.classList.toggle('active', x === b));
    apply();
  }));

  function updateSummary(items) {
    if (kpiGrid && items.length) {
      const topOv = items.slice().sort((a, b) => (hasVisionSuite ? (b._text_score - a._text_score) : (b.overall.overall_score - a.overall.overall_score)))[0];
      const topNr = items.slice().sort((a, b) => ((b._noref_score ?? b.overall.overall_score) - (a._noref_score ?? a.overall.overall_score)))[0];
      const topEff = items.slice().sort((a, b) => (b.overall.token_efficiency_score - a.overall.token_efficiency_score))[0];
      const kList = items.filter(e => typeof e.overall.mean_kernel_speedup === 'number');
      const topK = kList.length ? kList.sort((a, b) => b.overall.mean_kernel_speedup - a.overall.mean_kernel_speedup)[0] : null;
      const locList = items.filter(e => String(e.quantization || '').toUpperCase() !== 'API');
      const topLoc = locList.length ? locList.sort((a, b) => (hasVisionSuite ? (b._text_score - a._text_score) : (b.overall.overall_score - a.overall.overall_score)))[0] : null;
      const ovVal = hasVisionSuite ? topOv._text_score : topOv.overall.overall_score;
      const c1 = isPointsSuite
        ? '<div class="card highlight"><div class="label">Top Total Points</div><div class="value">' + fmtPts(topOv.overall.total_points ?? (ovVal / 100 * maxPointsSuite), maxPointsSuite) + '</div><div class="meta">' + esc(topOv.model + ' · ' + topOv.quantization) + '</div></div>'
        : '<div class="card highlight"><div class="label">' + (hasVisionSuite ? 'Top Overall (No Vision)' : 'Top Overall Score') + '</div><div class="value">' + ovVal.toFixed(2) + '%</div><div class="meta">' + esc(topOv.model + ' · ' + topOv.quantization) + '</div></div>';
      const c2 = hasVisionSuite
        ? '<div class="card sky-card"><div class="label">Top Score (Excl. Refusals)</div><div class="value">' + (topNr._noref_score ?? topNr.overall.overall_score).toFixed(2) + '%</div><div class="meta">' + esc(topNr.model) + (topNr._txt_refusals ? (' · ' + topNr._txt_refusals + ' refused') : ' · 0 refusals') + '</div></div>'
        : '<div class="card sky-card"><div class="label">Top Token-Efficiency</div><div class="value">' + topEff.overall.token_efficiency_score.toFixed(2) + '</div><div class="meta">' + esc(topEff.model + ' · ' + topEff.quantization) + '</div></div>';
      const paretoN = items.filter(e => e._pareto).length;
      const c3 = topLoc
        ? '<div class="card gold-card"><div class="label">' + (isPointsSuite ? 'Top Local Model' : (hasVisionSuite ? 'Top Local Quant (No Vision)' : 'Top Local Quant #1')) + '</div><div class="value">' + (isPointsSuite ? fmtPts(topLoc.overall.total_points ?? (topLoc.overall.overall_score / 100 * maxPointsSuite), maxPointsSuite) : ((hasVisionSuite ? topLoc._text_score : topLoc.overall.overall_score).toFixed(2) + '%')) + '</div><div class="meta">' + esc(topLoc.model + ' (' + topLoc.quantization + ')') + '</div></div>'
        : '<div class="card gold-card"><div class="label">Pareto-Optimal Runs</div><div class="value">' + paretoN + '</div><div class="meta">of ' + items.length + ' verified runs</div></div>';
      const c4 = topK
        ? '<div class="card rose-card"><div class="label">Fastest C++20 SIMD Kernel</div><div class="value">' + topK.overall.mean_kernel_speedup.toFixed(2) + '×</div><div class="meta">' + esc(topK.model) + ' · A/B verified</div></div>'
        : '<div class="card rose-card"><div class="label">Matching Runs</div><div class="value">' + items.length + '</div><div class="meta">of ' + allData.length + ' verified runs</div></div>';
      kpiGrid.innerHTML = c1 + c2 + c3 + c4;
    }
  }

  function apply() {
    if (filterBar) filterBar.classList.toggle('filters-standalone', currentView === 'aa');
    if (fSort) fSort.style.display = currentView === 'aa' ? 'none' : '';
    const term = (q && q.value || '').trim().toLowerCase();
    const s = fSuite ? fSuite.value : '', qt = fQuant ? fQuant.value : '', bk = fBack ? fBack.value : '';
    const cf = fCfg ? fCfg.value : '', capF = fCap ? fCap.value : '', po = !!(fPareto && fPareto.checked), ocOnly = !!(fOc && fOc.checked);
    const sortKey = activeSortKey;
    const dir = activeSortDir;
    const getVal = e => {
      if (sortKey.startsWith('lang_')) {
        const lk = sortKey.slice(5);
        const ld = e.languages && e.languages[lk];
        return (ld && typeof ld.accuracy === 'number') ? ld.accuracy : null;
      }
      const v = ({
        score: hasVisionSuite ? (e._text_score != null ? e._text_score : e.overall.overall_score) : e.overall.overall_score,
        noref: e._noref_score != null ? e._noref_score : (e._text_score != null ? e._text_score : e.overall.overall_score),
        allscore: e.overall.overall_score,
        text: e._text_score != null ? e._text_score : e.overall.overall_score,
        vision: e._vision_score != null ? e._vision_score : null,
        kernel: e.overall.mean_kernel_speedup != null ? e.overall.mean_kernel_speedup : null,
        eff: e.overall.token_efficiency_score,
        fmt: e.overall.format_accuracy != null ? e.overall.format_accuracy : null,
        tok: e.overall.mean_completion_tokens, cut: e.overall.cutoffs, date: e.date
      })[sortKey];
      return v === undefined ? null : v;
    };
    const cmpVal = (va, vb) => {
      const aMiss = va === null || (typeof va === 'number' && isNaN(va));
      const bMiss = vb === null || (typeof vb === 'number' && isNaN(vb));
      if (aMiss && bMiss) return 0;
      if (aMiss) return 1;
      if (bMiss) return -1;
      if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * dir;
      return String(va).localeCompare(String(vb)) * dir;
    };
    const cfgMatch = (status, hasCfg) => (!cf || (cf === 'with' && hasCfg) || (cf === status));
    const capMatch = (mt) => (!capF || (capF === 'uncapped' && (mt == null || mt <= 0)) || (capF === 'capped' && mt != null && mt > 0) || (capF === 'tight' && mt != null && mt > 0 && mt < 131072));
    const scopeMatch = (isLocal) => (currentScope === 'all' || (currentScope === 'local' && isLocal) || (currentScope === 'api' && !isLocal));
    const baseFiltered = allData.filter(e => {
      const capS = fmtCapShort(e.max_tokens);
      const capHay = capS ? (' cap capped cap:' + capS + ' ' + capS + ' ' + e.max_tokens) : ' nocap uncapped';
      const effHay = (e.reasoning_effort || e._effort) ? (' ' + (e.reasoning_effort || e._effort) + ' think:' + (e.reasoning_effort || e._effort)) : '';
      const hay = (e.model + ' ' + e.quantization + ' ' + e.label + ' ' + e.backend + ' ' + e.hardware + ' ' + e.suite + ' ' + ((e._oc && e._oc.tag) || '') + effHay + capHay).toLowerCase();
      const ci = e._config_info || {status: 'missing', has_config: false};
      const isLoc = String(e.quantization || '').toUpperCase() !== 'API';
      return (!term || hay.includes(term))
        && (!s || e.suite === s) && (!qt || e.quantization === qt)
        && (!bk || e.backend === bk) && cfgMatch(ci.status, !!ci.has_config)
        && capMatch(e.max_tokens)
        && scopeMatch(isLoc)
        && (!ocOnly || (e._oc && e._oc.is_oc));
    });
    // Compute Pareto frontier on the active filtered subset (so Local / Radiance Pareto works!)
    const subParetoIdx = new Set();
    baseFiltered.forEach(e => {
      const ye = metricVal(e, paretoMetric) ?? e.overall.overall_score;
      const xe = e.overall.mean_completion_tokens;
      const dom = baseFiltered.some(o => {
        if (o === e || o.suite !== e.suite) return false;
        const yo = metricVal(o, paretoMetric) ?? o.overall.overall_score;
        const xo = o.overall.mean_completion_tokens;
        return yo >= ye - 1e-9 && xo <= xe + 1e-9 && (yo > ye + 1e-9 || xo < xe - 1e-9);
      });
      if (!dom) subParetoIdx.add(e._idx);
    });
    const filtered = (po ? baseFiltered.filter(e => subParetoIdx.has(e._idx)) : baseFiltered).sort((a, b) => cmpVal(getVal(a), getVal(b)));
    updateSummary(filtered);
    renderPareto(filtered);

    if (tbl) {
      tbl.querySelectorAll('thead th.sortable[data-sort]').forEach(th => {
        const isAct = th.dataset.sort === sortKey;
        th.classList.toggle('sort-desc', isAct && dir === -1);
        th.classList.toggle('sort-asc', isAct && dir === 1);
      });
    }

    const visibleIdx = new Set(filtered.map(e => String(e._idx)));
    if (tbody) {
      const trs = Array.from(tbody.querySelectorAll('tr[data-idx]'));
      const rowVal = tr => {
        if (sortKey.startsWith('lang_')) {
          const v = parseFloat(tr.getAttribute('data-lang-' + sortKey.slice(5)));
          return (isNaN(v) || v < 0) ? null : v;
        }
        if (sortKey === 'date') return tr.dataset.date || null;
        const raw = tr.dataset[sortKey];
        const v = parseFloat(raw);
        if (isNaN(v)) return null;
        if ((sortKey === 'vision' || sortKey === 'kernel' || sortKey === 'fmt') && v < 0) return null;
        return v;
      };
      trs.sort((a, b) => cmpVal(rowVal(a), rowVal(b)));
      let rank = 1;
      trs.forEach(tr => {
        tbody.appendChild(tr);
        const ok = visibleIdx.has(tr.getAttribute('data-idx'));
        tr.style.display = ok ? '' : 'none';
        if (ok) {
          const badge = tr.querySelector('.rank-badge');
          if (badge) {
            badge.textContent = String(rank);
            badge.className = 'rank-badge' + (rank <= 3 ? ' rank-' + rank : '');
          }
          rank += 1;
        }
      });
    }

    if (tblPanel && dynPanel) {
      if (currentView === 'table') {
        tblPanel.classList.remove('hidden');
        dynPanel.classList.add('hidden');
      } else {
        tblPanel.classList.add('hidden');
        dynPanel.classList.remove('hidden');
        if (currentView === 'cards') dynPanel.innerHTML = renderCardsView(filtered);
        else if (currentView === 'bars') dynPanel.innerHTML = renderBarsView(filtered);
        else if (currentView === 'matrix') dynPanel.innerHTML = renderMatrixView(filtered);
        else if (currentView === 'aa') {
          dynPanel.innerHTML = renderAAView(filtered);
          syncAAView();
        }
      }
    }
    if (chartBox) chartBox.style.display = 'none';
  }
  [q, fSuite, fQuant, fBack, fCfg, fCap, fPareto, fOc, fZoom].forEach(el => {
    if (el) el.addEventListener(el.type === 'search' ? 'input' : 'change', apply);
  });
  if (fSort) {
    fSort.addEventListener('change', () => {
      const [k, d] = fSort.value.split(':');
      activeSortKey = k || 'score';
      activeSortDir = parseInt(d, 10) || -1;
      apply();
    });
  }
  if (tbl) {
    tbl.querySelectorAll('thead th.sortable[data-sort]').forEach(th => {
      th.addEventListener('click', () => {
        const k = th.dataset.sort;
        if (activeSortKey === k) {
          activeSortDir = -activeSortDir;
        } else {
          activeSortKey = k;
          activeSortDir = (k === 'tok' || k === 'cut') ? 1 : -1;
        }
        if (fSort) {
          const opt = activeSortKey + ':' + activeSortDir;
          if (Array.from(fSort.options).some(o => o.value === opt)) fSort.value = opt;
        }
        apply();
      });
    });
  }

  const dBack = document.getElementById('lb-detail-backdrop');
  const dClose = document.getElementById('lb-detail-close');
  const dDialog = dBack ? dBack.querySelector('.lb-detail-dialog') : null;
  const dTitle = document.getElementById('lb-detail-title');
  const dBadges = document.getElementById('lb-detail-badges');
  const dBody = document.getElementById('lb-detail-body');
  let detailReturnFocus = null;

  function showDetail(trigger, dialogType) {
    if (!dBack) return;
    const type = dialogType || 'run';
    detailReturnFocus = trigger || document.activeElement;
    if (dDialog) {
      dDialog.classList.toggle('lb-eval-dialog', type === 'eval');
      dDialog.classList.toggle('lb-chart-dialog', type === 'chart');
    }
    dBack.classList.add('open');
    dBack.setAttribute('aria-hidden', 'false');
    if (dClose) dClose.focus();
  }

  function pctStr(v) { return (typeof v === 'number' && isFinite(v)) ? (v * 100).toFixed(2) + '%' : '—'; }
  function numStr(v, d) { return (typeof v === 'number' && isFinite(v)) ? v.toFixed(d === undefined ? 2 : d) : '—'; }
  function openDetail(idx, trigger) {
    const e = allData[idx];
    if (!e || !dBack || !dTitle || !dBody) return;
    const ov = e.overall || {};
    const oc = e._oc || {};
    const ci = e._config_info || {has_config: false, status: 'missing', flags: [], notes: []};
    const capLbl = e.max_tokens ? ('cap ' + e.max_tokens) : 'no cap';
    dTitle.textContent = e.model + ' · ' + (oc.base_quant || e.quantization);
    const verPill = e.suite_version ? '<span class="pill">' + esc(e.suite_version) + '</span>' : '';
    dBadges.innerHTML =
      ocBadgeHtml(e, true) +
      deltaHtml(e) +
      effortPillHtml(e) +
      capPillHtml(e) +
      '<span class="quant-tag">' + esc(e.suite) + ' (' + esc(capLbl) + ')</span>' +
      verPill +
      (e._pareto ? '<span class="pill accent">PARETO</span>' : '<span class="pill">dominated</span>') +
      cfgBadgeHtml(ci);

    const effVal = aaModelParts(e).effort;
    const sampObj = (e.sampling && Object.keys(e.sampling).length) ? e.sampling : ((e._sampling && Object.keys(e._sampling).length) ? e._sampling : (ci.sampling || {}));
    const sampStr = ['temperature', 'top_p', 'top_k', 'min_p']
      .filter(k => sampObj && sampObj[k] != null)
      .map(k => (k === 'temperature' ? 'temp' : k) + '=' + sampObj[k])
      .join(' · ');
    const capMetaVal = e.max_tokens ? (Number(e.max_tokens).toLocaleString('en-US') + ' tok/turn (capped)') : 'Uncapped (no cap)';
    const metaParts = [
      '<strong>Backend:</strong> ' + esc(e.backend),
      '<strong>Label:</strong> ' + esc(e.label),
      '<strong>Hardware:</strong> ' + esc(e.hardware),
      '<strong>Token Cap:</strong> ' + esc(capMetaVal),
      '<strong>Thinking:</strong> ' + esc(effVal === 'Default' ? 'Default (unspecified)' : effVal),
      '<strong>Date:</strong> ' + esc(e.date),
    ];
    if (sampStr) metaParts.push('<strong>Sampling:</strong> ' + esc(sampStr));
    if (e.submitter) metaParts.push('<strong>Submitter:</strong> ' + esc(e.submitter));
    let html = '<div class="lb-detail-meta">' + metaParts.map(x => '<span>' + x + '</span>').join('') + '</div>';
    if (e.notes) html += '<div class="lb-detail-notes">' + esc(e.notes) + '</div>';

    const kpis = [
      isPointsSuite
        ? ['Total Points', fmtPts(ov.total_points ?? (ov.overall_score / 100 * maxPointsSuite), ov.max_points || maxPointsSuite), numStr(ov.overall_score) + ' avg pts/task']
        : ['Overall Score', numStr(ov.overall_score), 'Acc ' + pctStr(ov.accuracy)],
      ['Token-Efficiency', numStr(ov.token_efficiency_score), numStr(ov.mean_completion_tokens, 1) + ' tok avg'],
      ['Cutoffs', String(ov.cutoffs != null ? ov.cutoffs : 0) + '/' + String(ov.n != null ? ov.n : '?'), ov.completed_accuracy != null ? ('Completed ' + pctStr(ov.completed_accuracy)) : ''],
    ];
    if (ov.content_accuracy != null) kpis.push(['Content Acc', pctStr(ov.content_accuracy), 'answer correctness']);
    if (ov.format_accuracy != null) kpis.push(['Format Acc', pctStr(ov.format_accuracy), 'strict output format']);
    if (ov.test_pass_rate != null) kpis.push(['Test Pass Rate', pctStr(ov.test_pass_rate), 'partial exec credit']);
    if (ov.mean_kernel_speedup != null) kpis.push(['Kernel Speedup', numStr(ov.mean_kernel_speedup, 2) + '×', 'mean C++20 A/B']);
    if (ov.loop_guards != null && ov.loop_guards > 0) kpis.push(['LoopGuard Aborts', String(ov.loop_guards), 'stuck repetition loops']);
    if (ov.refusals != null && ov.refusals > 0) kpis.push(['Refusals', String(ov.refusals) + '/' + String(ov.n != null ? ov.n : '?'), 'safety filter / model refusals']);
    if (ov.pair_accuracy != null) kpis.push(['Pair Acc', pctStr(ov.pair_accuracy), 'both variants correct']);
    if (ov.mean_wall_s != null) kpis.push(['Mean Wall', numStr(ov.mean_wall_s, 1) + ' s', 'per task']);
    html += '<div class="lb-detail-kpis">' + kpis.map(([k, v, s]) =>
      '<div class="lb-kpi"><div class="k">' + esc(k) + '</div><div class="v">' + esc(v) + '</div>' + (s ? '<div class="s">' + esc(s) + '</div>' : '') + '</div>'
    ).join('') + '</div>';

    const tiers = e.tiers && typeof e.tiers === 'object' ? Object.entries(e.tiers) : [];
    if (tiers.length) {
      tiers.sort((a, b) => (a[0] === 'core' ? -1 : b[0] === 'core' ? 1 : a[0].localeCompare(b[0])));
      html += '<div class="lb-detail-h">Tiers (Core vs. Breakthrough)</div><div class="lb-cat-list">' + tiers.map(([name, t]) => {
        const p = Math.max(0, Math.min(100, (t.accuracy || 0) * 100));
        const sub = [];
        if (t.n != null) sub.push('n=' + t.n);
        if (t.content_accuracy != null) sub.push('content ' + pctStr(t.content_accuracy));
        if (t.format_accuracy != null) sub.push('fmt ' + pctStr(t.format_accuracy));
        if (t.cutoffs != null) sub.push('cut ' + t.cutoffs);
        return '<div class="lb-cat-item"><div class="lb-cat-top"><span>' + esc(name) + '</span><span>' + esc(pctStr(t.accuracy)) + '</span></div>' +
          '<div class="lb-cat-track"><div class="lb-cat-fill" style="width:' + p.toFixed(1) + '%"></div></div>' +
          (sub.length ? '<div class="lb-cat-sub">' + esc(sub.join(' · ')) + '</div>' : '') + '</div>';
      }).join('') + '</div>';
    }

    const langs = e.languages && typeof e.languages === 'object' ? Object.entries(e.languages) : [];
    if (langs.length) {
      const langNames = {cpp:'C++20', rust:'Rust', go:'Go', typescript:'TypeScript', python:'Python', sql:'SQL'};
      langs.sort((a, b) => isPointsSuite
        ? (((b[1].mean_points || 0) - (a[1].mean_points || 0)) || a[0].localeCompare(b[0]))
        : ((b[1].accuracy - a[1].accuracy) || a[0].localeCompare(b[0])));
      html += '<div class="lb-detail-h">Coding by Language (' + langs.length + ')</div><div class="lb-cat-list">' + langs.map(([name, l]) => {
        const p = Math.max(0, Math.min(100, isPointsSuite && l.mean_points != null ? l.mean_points : (l.accuracy || 0) * 100));
        const sub = [];
        if (l.n != null) sub.push('n=' + l.n);
        if (isPointsSuite && l.total_points != null) sub.push(fmtPts(l.total_points, l.max_points));
        else if (l.test_pass_rate != null) sub.push('tests ' + pctStr(l.test_pass_rate));
        if (l.cutoffs != null) sub.push('cut ' + l.cutoffs);
        const disp = Object.prototype.hasOwnProperty.call(langNames, name) ? langNames[name] : name;
        const valTxt = isPointsSuite && l.mean_points != null ? (numStr(l.mean_points, 1) + ' pts') : pctStr(l.accuracy);
        return '<div class="lb-cat-item"><div class="lb-cat-top"><span>' + esc(disp) + '</span><span>' + esc(valTxt) + '</span></div>' +
          '<div class="lb-cat-track"><div class="lb-cat-fill" style="width:' + p.toFixed(1) + '%"></div></div>' +
          (sub.length ? '<div class="lb-cat-sub">' + esc(sub.join(' · ')) + '</div>' : '') + '</div>';
      }).join('') + '</div>';
    }

    const cats = e.categories && typeof e.categories === 'object' ? Object.entries(e.categories) : [];
    if (cats.length) {
      cats.sort((a, b) => isPointsSuite
        ? (((b[1].total_points || 0) - (a[1].total_points || 0)) || a[0].localeCompare(b[0]))
        : ((a[1].accuracy - b[1].accuracy) || a[0].localeCompare(b[0])));
      html += '<div class="lb-detail-h">Categories (' + cats.length + ')</div><div class="lb-cat-list">' + cats.map(([name, c]) => {
        const p = Math.max(0, Math.min(100, isPointsSuite && c.mean_points != null ? c.mean_points : (c.accuracy || 0) * 100));
        const sub = [];
        if (c.n != null) sub.push('n=' + c.n);
        if (isPointsSuite && c.mean_points != null) sub.push('avg ' + numStr(c.mean_points, 1) + '/100');
        else {
          if (c.content_accuracy != null) sub.push('content ' + pctStr(c.content_accuracy));
          if (c.format_accuracy != null) sub.push('fmt ' + pctStr(c.format_accuracy));
        }
        if (c.cutoffs != null) sub.push('cut ' + c.cutoffs);
        if (c.refusals != null && c.refusals > 0) sub.push('refused ' + c.refusals);
        const valTxt = isPointsSuite && c.total_points != null ? fmtPts(c.total_points, c.max_points || (c.n * 100)) : pctStr(c.accuracy);
        return '<div class="lb-cat-item"><div class="lb-cat-top"><span>' + esc(catShort(name)) + '</span><span>' + esc(valTxt) + '</span></div>' +
          '<div class="lb-cat-track"><div class="lb-cat-fill" style="width:' + p.toFixed(1) + '%"></div></div>' +
          (sub.length ? '<div class="lb-cat-sub">' + esc(sub.join(' · ')) + '</div>' : '') + '</div>';
      }).join('') + '</div>';
    }

    const doms = e.domains && typeof e.domains === 'object' ? Object.entries(e.domains) : [];
    if (doms.length) {
      doms.sort((a, b) => isPointsSuite
        ? (((b[1].mean_points || 0) - (a[1].mean_points || 0)) || a[0].localeCompare(b[0]))
        : ((a[1].accuracy - b[1].accuracy) || a[0].localeCompare(b[0])));
      const hasContent = !isPointsSuite && doms.some(([, d]) => d.content_accuracy != null);
      html += '<div class="lb-detail-h">Tasks / Families (' + doms.length + ')</div><div class="lb-dom-wrap"><table><thead><tr>' +
        '<th class="left">Task</th><th>n</th><th>' + (isPointsSuite ? 'Points' : 'Accuracy') + '</th>' +
        (isPointsSuite ? '<th>Avg / 100</th>' : (hasContent ? '<th>Content</th>' : '')) + '<th>Cutoffs</th></tr></thead><tbody>' +
        doms.map(([name, d]) => {
          const mainCell = isPointsSuite && d.total_points != null
            ? fmtPts(d.total_points, d.max_points || (d.n * 100))
            : pctStr(d.accuracy);
          const secCell = isPointsSuite
            ? ('<td>' + esc(d.mean_points != null ? numStr(d.mean_points, 1) : '—') + '</td>')
            : (hasContent ? ('<td>' + esc(pctStr(d.content_accuracy)) + '</td>') : '');
          return '<tr><td class="left"><code>' + esc(name) + '</code></td><td>' + esc(d.n != null ? d.n : '—') + '</td>' +
            '<td><strong>' + esc(mainCell) + '</strong>' + (d.refusals ? ' <span class="pill warn" title="Blocked by safety filter or refused">' + esc(d.refusals + ' refused') + '</span>' : '') + '</td>' +
            secCell + '<td>' + esc(d.cutoffs != null ? d.cutoffs : '—') + '</td></tr>';
        }).join('') + '</tbody></table></div>';
    }

    if (ci && ci.has_config) {
      html += '<div class="lb-detail-h">Engine Config Audit</div>';
      if (ci.flags && ci.flags.length) {
        html += '<div class="meta" style="color:var(--neg);margin-bottom:4px">Lossy flags: ' + esc(ci.flags.join('; ')) + '</div>';
      }
      if (ci.notes && ci.notes.length) {
        html += '<div class="meta" style="margin-bottom:4px">Notes: ' + esc(ci.notes.join('; ')) + '</div>';
      }
      if (ci.path || ci.sha256) {
        html += '<div class="pr-path">' + esc(ci.path || '') + (ci.sha256 ? (' · sha256 ' + esc(String(ci.sha256).slice(0, 12))) : '') + '</div>';
      }
      if (e._config_text) {
        html += '<details><summary>View raw config</summary><pre class="lb-cfg-pre"><code>' + esc(e._config_text) + '</code></pre></details>';
      }
    }

    dBody.innerHTML = html;
    showDetail(trigger, 'run');
  }

  function openAABenchmarkDetail(key, trigger) {
    const bench = aaBenchmarks(aaCurrentItems).find(b => String(b.key) === String(key));
    if (!bench || !dBack || !dTitle || !dBadges || !dBody) return;
    const summary = aaBenchmarkSummary(bench);
    dTitle.textContent = bench.label;
    dBadges.innerHTML = '<span class="pill accent">' + esc(bench.group) + '</span>' +
      (bench.kind === 'domain' && String(bench.key).startsWith('cal_') ? '<span class="pill">Calibration mirror</span>' : '');
    let html = '<div class="lb-eval-summary"><p class="lb-eval-description">' + esc(summary.description) + '</p>' +
      '<div class="lb-eval-facts">' +
      '<section class="lb-eval-fact"><h4>Chart metric</h4><p>' + esc(summary.metric) + '</p></section>' +
      '<section class="lb-eval-fact"><h4>Scoring &amp; interpretation</h4><p>' + esc(summary.scoring) + '</p></section></div>';
    if (summary.task) html += '<div class="lb-eval-task">Task family: <code>' + esc(summary.task) + '</code></div>';
    dBody.innerHTML = html + '</div>';
    showDetail(trigger, 'eval');
  }

  function openAAChartDetail(trigger) {
    const card = trigger.closest('.aa-chart-card');
    const source = card ? card.querySelector('.aa-chart-scroll > .aa-chart-svg') : null;
    if (!card || !source || !dBack || !dTitle || !dBadges || !dBody) return;
    const bench = aaBenchmarks(aaCurrentItems).find(b => String(b.key) === String(trigger.dataset.aaExpand));
    const title = card.querySelector('.aa-chart-title-label');
    const subtitle = card.querySelector('.aa-chart-sub');
    const clone = source.cloneNode(true);
    clone.removeAttribute('style');
    clone.classList.add('lb-chart-modal-svg');
    dTitle.textContent = bench ? bench.label : (title ? title.textContent : 'Expanded chart');
    dBadges.innerHTML = '<span class="pill accent">' + esc(bench ? bench.group : 'Evaluation') + '</span>';
    dBody.innerHTML = '<p class="lb-chart-modal-sub">' + esc(subtitle ? subtitle.textContent : '') + '</p>' +
      '<div class="lb-chart-modal-scroll"></div>';
    dBody.querySelector('.lb-chart-modal-scroll').appendChild(clone);
    showDetail(trigger, 'chart');
  }

  function closeDetail() {
    if (!dBack || !dBack.classList.contains('open')) return;
    dBack.classList.remove('open');
    dBack.setAttribute('aria-hidden', 'true');
    const returnFocus = detailReturnFocus;
    detailReturnFocus = null;
    if (returnFocus && returnFocus.isConnected && typeof returnFocus.focus === 'function') returnFocus.focus();
  }
  function handleActivate(ev) {
    const tgt = ev.target && ev.target.closest ? ev.target.closest('[data-idx]') : null;
    if (!tgt) return;
    if (ev.type === 'keydown' && ev.key !== 'Enter' && ev.key !== ' ') return;
    if (ev.type === 'keydown') ev.preventDefault();
    const idx = parseInt(tgt.getAttribute('data-idx'), 10);
    const returnTrigger = dBody && dBody.contains(tgt) && detailReturnFocus ? detailReturnFocus : tgt;
    if (!isNaN(idx)) openDetail(idx, returnTrigger);
  }
  [paretoBox, chartBox, tbody, dynPanel, dBody].forEach(el => {
    if (!el) return;
    el.addEventListener('click', handleActivate);
    el.addEventListener('keydown', handleActivate);
  });
  if (dClose) dClose.addEventListener('click', closeDetail);
  if (dBack) dBack.addEventListener('click', ev => { if (ev.target === dBack) closeDetail(); });
  const legDd = document.getElementById('oc-legacy-dd');
  if (legDd) {
    document.addEventListener('click', ev => { if (legDd.open && !legDd.contains(ev.target)) legDd.open = false; });
  }
  document.addEventListener('keydown', ev => {
    const detailOpen = dBack && dBack.classList.contains('open');
    if (detailOpen && ev.key === 'Tab') {
      const focusable = Array.from(dBack.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])'))
        .filter(el => el.getClientRects().length > 0);
      const first = focusable[0], last = focusable[focusable.length - 1];
      if (first && last) {
        const active = document.activeElement;
        if (ev.shiftKey && (active === first || !dBack.contains(active))) {
          ev.preventDefault();
          last.focus();
        } else if (!ev.shiftKey && (active === last || !dBack.contains(active))) {
          ev.preventDefault();
          first.focus();
        }
      }
    }
    if (ev.key === 'Escape') {
      if (detailOpen) closeDetail();
      if (legDd && legDd.open) legDd.open = false;
    }
  });
  setView(currentView);
})();
"""


def render_leaderboard_html(
    entries,
    *,
    report_href="report.html",
    repo_url="https://github.com/Code000-211/microBenchmark",
    is_legacy=False,
    legacy_href=None,
    legacy_v40_href=None,
    legacy_v32_href=None,
    legacy_v31_href=None,
    legacy_v3_href=None,
    legacy_v2_href=None,
    legacy_v1_href=None,
    current_href="index.html",
    current_count=None,
    v4_href=None,
    v4_count=None,
    legacy_count=None,
    legacy_v40_count=None,
    legacy_v32_count=None,
    legacy_v31_count=None,
    legacy_v3_count=None,
    legacy_v2_count=None,
    legacy_v1_count=None,
    active_tab=None,
):
    """Render Public PR-driven Leaderboard (Current v5.0, Legacy v4.0, Legacy v3.2, Legacy v3.1, Legacy v3.0, Legacy v2, or Legacy v1 archive)."""
    ranked = sorted(entries, key=lambda e: (-e["overall"]["overall_score"], e["overall"]["mean_completion_tokens"]))
    flags = compute_pareto_flags(ranked)
    oc_metas = _compute_opencast_metas(ranked)
    has_any_oc = any(m["is_oc"] for m in oc_metas)
    best_score = ranked[0] if ranked else None
    best_oc = oc_metas[0] if oc_metas else {"is_oc": False, "tag": "", "base_quant": ""}
    best_eff = max(ranked, key=lambda e: e["overall"]["token_efficiency_score"]) if ranked else None
    pareto_cnt = sum(flags)
    suites = sorted({e["suite"] for e in ranked})
    quants = sorted({e["quantization"] for e in ranked})
    backends = sorted({e["backend"] for e in ranked})
    unique_models = len({(e["model"], e["quantization"]) for e in ranked})

    def _split_text_vision(entry):
        ov = entry["overall"]
        n = int(ov.get("n") or 0)
        passed = round(float(ov.get("accuracy") or 0.0) * n)
        ref = int(ov.get("refusals") or 0)
        mm = (entry.get("categories") or {}).get("multimodal")
        if isinstance(mm, dict) and int(mm.get("n") or 0) > 0 and n > int(mm.get("n") or 0):
            mm_n = int(mm["n"])
            mm_p = round(float(mm.get("accuracy") or 0.0) * mm_n)
            mm_ref = int(mm.get("refusals") or 0)
            txt_n = n - mm_n
            txt_p = passed - mm_p
            txt_ref = max(0, ref - mm_ref)
            txt_sc = round((txt_p / txt_n) * 100.0, 2)
            unb_sc = round((txt_p / max(1, txt_n - txt_ref)) * 100.0, 2)
            vis_sc = round(float(mm.get("accuracy") or 0.0) * 100.0, 2)
            return txt_sc, unb_sc, vis_sc, txt_ref
        base_sc = round(float(ov.get("overall_score") or 0.0), 2)
        unb_sc = round((passed / max(1, n - ref)) * 100.0, 2) if (n > 0 and ref > 0) else base_sc
        return base_sc, unb_sc, None, ref

    # Pre-check if this suite has multimodal tasks; if so, Overall = No-Vision score!
    has_vision = any(_split_text_vision(e)[2] is not None for e in entries)
    if has_vision:
        ranked = sorted(entries, key=lambda e: (-_split_text_vision(e)[0], -_split_text_vision(e)[1], e["overall"]["mean_completion_tokens"]))
        flags = compute_pareto_flags(ranked)
        oc_metas = _compute_opencast_metas(ranked)
        has_any_oc = any(m["is_oc"] for m in oc_metas)
        best_score = ranked[0] if ranked else None
        best_oc = oc_metas[0] if oc_metas else {"is_oc": False, "tag": "", "base_quant": ""}
        pareto_cnt = sum(flags)

    tv_tuples = [_split_text_vision(e) for e in ranked]
    has_refusals = any(t[3] > 0 for t in tv_tuples)
    has_kernel = any(isinstance(e["overall"].get("mean_kernel_speedup"), (int, float)) for e in ranked)
    max_kernel = max((float(e["overall"].get("mean_kernel_speedup") or 0.0) for e in ranked), default=1.0) or 1.0
    has_langs = any(bool(e.get("languages")) for e in ranked)
    local_entries = [(e, tv) for e, tv in zip(ranked, tv_tuples) if str(e.get("quantization") or "").upper() != "API"]
    api_entries = [(e, tv) for e, tv in zip(ranked, tv_tuples) if str(e.get("quantization") or "").upper() == "API"]
    best_noref_pair = max(zip(ranked, tv_tuples), key=lambda p: (p[1][1], p[1][0])) if ranked else None
    best_loc_pair = max(local_entries, key=lambda p: (p[1][0], p[0]["overall"]["overall_score"])) if local_entries else None
    kernel_entries = [e for e in ranked if isinstance(e["overall"].get("mean_kernel_speedup"), (int, float))]
    best_kernel = max(kernel_entries, key=lambda e: float(e["overall"]["mean_kernel_speedup"])) if kernel_entries else None

    def opts(vals):
        return "".join(f'<option value="{escape(v)}">{escape(v)}</option>' for v in vals)

    tab = active_tab or ("legacy" if is_legacy else "v3")
    is_any_legacy = tab in ("legacy", "v40_legacy", "v32_legacy", "v31_legacy", "v3_legacy", "v2", "v1") or is_legacy

    has_split_legacy = bool(legacy_v40_href or legacy_v32_href or legacy_v31_href or legacy_v3_href or legacy_v2_href or legacy_v1_href)
    cur_lbl = f"Leaderboard {CURRENT_SUITE_VERSION} ({current_count})" if (current_count is not None and (has_split_legacy or v4_href)) else (
        f"Leaderboard ({current_count})" if current_count is not None else "Leaderboard"
    )
    cur_short_lbl = f"{CURRENT_SUITE_VERSION} ({current_count})" if current_count is not None else CURRENT_SUITE_VERSION
    v4_link = ""
    if v4_href:
        v4_lbl = f"Leaderboard {LIVE_V4_VERSION} ({v4_count})" if v4_count is not None else f"Leaderboard {LIVE_V4_VERSION}"
        v4_short = f"{LIVE_V4_VERSION} ({v4_count})" if v4_count is not None else LIVE_V4_VERSION
        v4_cls = "navlink active" if tab == "v4" else "navlink"
        v4_link = (
            f'<a class="{v4_cls}" href="{escape(v4_href)}" aria-label="{escape(v4_lbl)}">'
            f'<span class="nav-label-full">{escape(v4_lbl)}</span>'
            f'<span class="nav-label-short">{escape(v4_short)}</span></a>'
        )
    leg_links = []
    if has_split_legacy:
        dd_items = []
        active_leg_lbl = None
        total_leg = 0
        has_counts = False
        for key, href, base_lbl, cnt, sub_txt in (
            ("v40_legacy", legacy_v40_href, "Legacy v4.0", legacy_v40_count, "64 tasks"),
            ("v32_legacy", legacy_v32_href, "Legacy v3.2", legacy_v32_count, "64 tasks"),
            ("v31_legacy", legacy_v31_href, "Legacy v3.1", legacy_v31_count, "100 tasks"),
            ("v3_legacy", legacy_v3_href, "Legacy v3.0", legacy_v3_count, "100 tasks"),
            ("v2", legacy_v2_href, "Legacy v2", legacy_v2_count, "64 tasks"),
            ("v1", legacy_v1_href, "Legacy v1", legacy_v1_count, "52 tasks"),
        ):
            if not href:
                continue
            item_lbl = f"{base_lbl} ({cnt})" if cnt is not None else base_lbl
            if cnt is not None:
                total_leg += cnt
                has_counts = True
            if tab == key:
                active_leg_lbl = item_lbl
            item_cls = "nav-dd-item active" if tab == key else "nav-dd-item"
            dd_items.append(
                f'<a class="{item_cls}" href="{escape(href)}">'
                f'<span>{escape(item_lbl)}</span>'
                f'<span class="nav-dd-sub">{escape(sub_txt)}</span></a>'
            )
        dd_lbl = active_leg_lbl or (f"Legacy ({total_leg})" if has_counts else "Legacy")
        dd_cls = "navlink active" if is_any_legacy else "navlink"
        leg_links.append(
            f'<details class="nav-dd" id="oc-legacy-dd">'
            f'<summary class="{dd_cls}"><span>{escape(dd_lbl)}</span><span class="dd-caret">▾</span></summary>'
            f'<div class="nav-dd-menu">{"".join(dd_items)}</div>'
            f'</details>'
        )
    elif legacy_href:
        leg_lbl = f"Legacy ({legacy_count})" if legacy_count is not None else "Legacy"
        leg_cls = "navlink active" if is_any_legacy else "navlink"
        leg_links.append(f'<a class="{leg_cls}" href="{escape(legacy_href)}">{escape(leg_lbl)}</a>')
    cur_cls = "navlink active" if tab in ("v3", "v5") else "navlink"
    nav = (
        '<nav class="topnav"><div class="topnav-inner">'
        f'<a class="brand" href="{escape(repo_url)}" aria-label="microBenchmark on GitHub"><span class="brand-dot"></span><span>microBenchmark</span></a>'
        f'<div class="navlinks"><a class="navlink" href="{escape(report_href)}" aria-label="Latest Report"><span class="nav-label-full">Latest Report</span><span class="nav-label-short">Report</span></a>'
        f'<a class="{cur_cls}" href="{escape(current_href)}" aria-label="{escape(cur_lbl)}"><span class="nav-label-full">{escape(cur_lbl)}</span><span class="nav-label-short">{escape(cur_short_lbl)}</span></a>'
        f'{v4_link}'
        f'{"".join(leg_links)}'
        '<button type="button" class="theme-btn" id="oc-theme-btn">Dark</button></div>'
        '</div></nav>'
    )

    if tab == "v4":
        page_title = "microBenchmark v4.0 Leaderboard"
        default_ver_lbl = LIVE_V4_VERSION
    elif tab == "v5":
        page_title = "microBenchmark v5.0 Leaderboard"
        default_ver_lbl = CURRENT_SUITE_VERSION
    elif tab == "v40_legacy":
        page_title = "microBenchmark Legacy v4.0 Leaderboard"
        default_ver_lbl = LEGACY_V40_VERSION
    elif tab == "v32_legacy":
        page_title = "microBenchmark Legacy v3.2 Leaderboard"
        default_ver_lbl = LEGACY_V32_VERSION
    elif tab == "v31_legacy":
        page_title = "microBenchmark Legacy v3.1 Leaderboard"
        default_ver_lbl = LEGACY_V31_VERSION
    elif tab == "v3_legacy":
        page_title = "microBenchmark Legacy v3.0 Leaderboard"
        default_ver_lbl = LEGACY_V3_VERSION
    elif tab == "v2":
        page_title = "microBenchmark Legacy v2 Leaderboard"
        default_ver_lbl = LEGACY_V2_VERSION
    elif tab == "v1":
        page_title = "microBenchmark Legacy v1 Leaderboard"
        default_ver_lbl = LEGACY_SUITE_VERSION
    elif is_any_legacy:
        page_title = "microBenchmark Legacy Leaderboard"
        default_ver_lbl = LEGACY_SUITE_VERSION
    else:
        page_title = "microBenchmark Leaderboard"
        default_ver_lbl = CURRENT_SUITE_VERSION

    def _oc_pill_html(ocm):
        if not ocm.get("is_oc"):
            return ""
        return f'<span class="oc-badge">⚡ {escape(ocm["tag"])}</span>'

    def _delta_pill_html(ocm):
        if not ocm.get("is_oc") or ocm.get("score_delta") is None:
            return ""
        sd = ocm["score_delta"]
        cls = "pos" if sd >= 0 else "neg"
        txt = f"{sd:+.2f} vs Stock"
        if ocm.get("tok_pct") is not None:
            txt += f" · {ocm['tok_pct']:+.1f}% tok"
        return f'<span class="delta-pill {cls}">{escape(txt)}</span>'

    top_card_oc = f' {_oc_pill_html(best_oc)}' if best_score and best_oc["is_oc"] else ""
    oc_filter_html = '<label><input type="checkbox" id="lb-oc-only"> ⚡ OpenCAST only</label>' if has_any_oc else ""
    show_noref_col = has_refusals or has_vision

    has_points = (not is_any_legacy and tab in ("v3", "v5") and not ranked) or any(
        (e.get("overall") or {}).get("scoring_mode") == "points" or (e.get("overall") or {}).get("max_points") is not None
        for e in ranked
    )
    max_pts_suite = max((int((e.get("overall") or {}).get("max_points") or 0) for e in ranked), default=3000) or 3000

    def _fmt_pts(val, mx=None):
        if val is None:
            return "—"
        s = f"{float(val):,.1f}"
        return f"{s} / {int(mx):,}" if mx else s

    c1_lbl = "Top Total Points" if has_points else ("Top Overall (No Vision)" if has_vision else "Top Overall Score")
    if best_score and has_points:
        b_tp = best_score["overall"].get("total_points")
        if b_tp is None:
            b_tp = (float(best_score["overall"]["overall_score"]) / 100.0) * max_pts_suite
        c1_val = _fmt_pts(b_tp, best_score["overall"].get("max_points") or max_pts_suite)
    else:
        c1_val = (_num(tv_tuples[0][0]) + "%" if has_vision else _num(best_score["overall"]["overall_score"]) + "%") if best_score else "—"

    if show_noref_col and best_noref_pair:
        nr_e, (nr_txt, nr_unb, nr_vis, nr_ref) = best_noref_pair
        nr_meta = f'{escape(nr_e["model"])}' + (f' · {nr_ref} refused' if nr_ref > 0 else ' · 0 refusals')
        c2_html = (
            '<div class="card sky-card"><div class="label">Top Score (Excl. Refusals)</div>'
            f'<div class="value">{nr_unb:.2f}%</div>'
            f'<div class="meta">{nr_meta}</div></div>'
        )
    else:
        c2_html = (
            '<div class="card sky-card"><div class="label">Top Token-Efficiency</div>'
            f'<div class="value">{_num(best_eff["overall"]["token_efficiency_score"]) if best_eff else "—"}</div>'
            f'<div class="meta">{escape(best_eff["model"]) + " · " + escape(best_eff["quantization"]) if best_eff else "no results"}</div></div>'
        )

    if best_loc_pair:
        le, (l_txt, l_unb, l_vis, l_ref) = best_loc_pair
        l_val = l_txt if has_vision else le["overall"]["overall_score"]
        l_sub = f'{escape(le["model"])} ({escape(le["quantization"])})'
        if l_vis is not None:
            l_sub += f' · Vis {l_vis:.0f}%'
        if has_points:
            l_tp = le["overall"].get("total_points")
            if l_tp is None:
                l_tp = (float(le["overall"]["overall_score"]) / 100.0) * max_pts_suite
            l_disp = _fmt_pts(l_tp, le["overall"].get("max_points") or max_pts_suite)
        else:
            l_disp = f"{l_val:.2f}%"
        c3_html = (
            f'<div class="card gold-card"><div class="label">{"Top Local Model" if has_points else ("Top Local Quant (No Vision)" if has_vision else "Top Local Quant #1")}</div>'
            f'<div class="value">{l_disp}</div>'
            f'<div class="meta">{l_sub}</div></div>'
        )
    else:
        c3_html = (
            '<div class="card gold-card"><div class="label">Pareto-Optimal Entries</div>'
            f'<div class="value">{pareto_cnt}</div>'
            f'<div class="meta">out of {len(ranked)} verified runs</div></div>'
        )

    if best_kernel:
        c4_html = (
            '<div class="card rose-card"><div class="label">Fastest C++20 SIMD Kernel</div>'
            f'<div class="value">{float(best_kernel["overall"]["mean_kernel_speedup"]):.2f}×</div>'
            f'<div class="meta">{escape(best_kernel["model"])} · A/B verified</div></div>'
        )
    else:
        c4_html = (
            '<div class="card rose-card"><div class="label">Model × Quant Combos</div>'
            f'<div class="value">{unique_models}</div>'
            f'<div class="meta">{len(suites)} suite(s) · {len(backends)} engine(s)</div></div>'
        )

    pareto_tabs_html = (
        '<div class="lb-metric-tabs" role="group" aria-label="Pareto Y-axis">'
        '<button type="button" class="lb-mtab active" data-metric="text">Overall (No Vision)</button>'
        '<button type="button" class="lb-mtab" data-metric="noref">Excl. Refusals</button>'
        '<button type="button" class="lb-mtab" data-metric="vision">Vision</button>'
        '<button type="button" class="lb-mtab" data-metric="overall">All (incl. Vision)</button>'
        '</div>'
    ) if has_vision else ""

    scope_chips_html = (
        '<div class="scope-chips" role="group" aria-label="Runtime scope">'
        f'<button type="button" class="scope-chip active" data-scope="all">All ({len(ranked)})</button>'
        f'<button type="button" class="scope-chip" data-scope="local">Local ({len(local_entries)})</button>'
        f'<button type="button" class="scope-chip" data-scope="api">API ({len(api_entries)})</button>'
        '</div>'
    ) if (local_entries and api_entries) else ""

    all_lang_cols = ("cpp", "python", "rust", "go", "typescript", "sql")
    lang_cols = tuple(lk for lk in all_lang_cols if any(lk in (e.get("languages") or {}) for e in ranked)) or all_lang_cols
    lang_hdrs = {"cpp": "C++", "python": "Py", "rust": "Rs", "go": "Go", "typescript": "TS", "sql": "SQL"}
    extra_sort_opts = ""
    if show_noref_col:
        extra_sort_opts += '<option value="noref:-1">Sort: Excl. Refusals ↓</option>'
    if has_vision:
        extra_sort_opts += '<option value="vision:-1">Sort: Vision ↓</option><option value="allscore:-1">Sort: All incl. Vision ↓</option>'
    if has_kernel:
        extra_sort_opts += '<option value="kernel:-1">Sort: Kernel Speedup ↓</option>'

    ov_th_lbl = "Total Points" if has_points else ("Overall (No Vis)" if has_vision else "Overall")
    th_cols = ['<th>#</th>', '<th class="left">Model &amp; Config</th>', f'<th class="sortable" data-sort="score">{ov_th_lbl}</th>']
    if show_noref_col:
        th_cols.append('<th class="sortable" data-sort="noref">Excl. Refusals</th>')
    if has_vision:
        th_cols.append('<th class="sortable" data-sort="vision">Vision</th>')
    if has_kernel:
        th_cols.append('<th class="sortable" data-sort="kernel">Kernel ×</th>')
    if has_langs:
        for lk in lang_cols:
            th_cols.append(f'<th class="hc sortable" data-sort="lang_{lk}" title="Click to sort by {lang_hdrs[lk]}">{lang_hdrs[lk]}</th>')
    th_cols.extend([
        '<th class="sortable" data-sort="fmt">Format</th>',
        '<th class="sortable" data-sort="eff">Eff.</th>',
        '<th class="sortable" data-sort="tok">Ø Tok</th>',
        '<th class="sortable" data-sort="cut">Cutoffs</th>',
        '<th>Config</th><th>Pareto</th>',
        '<th class="sortable" data-sort="date">Date</th>',
    ])
    total_cols = len(th_cols)

    body = [
        '<div class="grid" id="lb-kpi-grid">',
        f'<div class="card highlight"><div class="label">{c1_lbl}</div>'
        f'<div class="value">{c1_val}</div>'
        f'<div class="meta">{escape(best_score["model"]) + " · " + escape(best_oc["base_quant"]) if best_score else "no results"}{top_card_oc}</div></div>',
        c2_html,
        c3_html,
        c4_html,
        '</div>',
        '<div class="lb-pareto-head">'
        + (
            '<h2>Total Points &amp; Token Efficiency</h2>'
            f'<div class="lb-pareto-ctrl">{scope_chips_html}'
            '<div class="lb-metric-tabs" role="group" aria-label="Hero chart sort">'
            '<button type="button" class="lb-mtab active" data-hero-sort="points">Sort: Total Points</button>'
            '<button type="button" class="lb-mtab" data-hero-sort="efficiency">Sort: Token Efficiency</button>'
            '</div></div>'
            if has_points else
            '<h2>Pareto Frontier · Score vs. Mean Tokens (Log Scale)</h2>'
            f'<div class="lb-pareto-ctrl">{scope_chips_html}{pareto_tabs_html}<label><input type="checkbox" id="lb-pareto-zoom"> Zoom top cluster</label></div>'
        )
        + '</div>',
        f'<div class="chart-card" id="lb-pareto-box">{"" if has_points else _multi_pareto_svg(ranked, flags)}</div>',
        '<div class="lb-toolbar-head">'
        '<h2>Leaderboard Rankings</h2>'
        '<div class="view-bar" role="group" aria-label="Display layout">'
        + (
            '<button type="button" class="view-btn active" data-view="aa" aria-pressed="true">Benchmark Bars</button>'
            '<button type="button" class="view-btn" data-view="table" aria-pressed="false">Table</button>'
            if has_points else
            '<button type="button" class="view-btn" data-view="table" aria-pressed="false">Table</button>'
            '<button type="button" class="view-btn" data-view="cards" aria-pressed="false">Podium &amp; Cards</button>'
            '<button type="button" class="view-btn" data-view="bars" aria-pressed="false">Score Bars</button>'
            '<button type="button" class="view-btn" data-view="matrix" aria-pressed="false">Category Matrix</button>'
            '<button type="button" class="view-btn active" data-view="aa" aria-pressed="true">Benchmark Bars</button>'
        )
        + '</div></div>',
        '<div class="filters filters-standalone">'
        f'{scope_chips_html}'
        '<input type="search" id="lb-search" placeholder="Search model, quant, hardware…">'
        f'<select id="lb-suite"><option value="">All Suites</option>{opts(suites)}</select>'
        f'<select id="lb-quant"><option value="">All Quants</option>{opts(quants)}</select>'
        f'<select id="lb-backend"><option value="">All Backends</option>{opts(backends)}</select>'
        '<select id="lb-config">'
        '<option value="">All Configs</option>'
        '<option value="with">With Config</option>'
        '<option value="lossless">Lossless</option>'
        '<option value="lossy">Lossy flags</option>'
        '<option value="unknown">Unclassified Config</option>'
        '<option value="missing">No config</option>'
        '</select>'
        + (
            '<select id="lb-cap">'
            '<option value="">All Token Caps</option>'
            '<option value="uncapped">Uncapped (no cap)</option>'
            '<option value="capped">Capped only</option>'
            '<option value="tight">Tight cap (&lt;128k)</option>'
            '</select>'
            if any(e.get("max_tokens") for e in ranked) and any(not e.get("max_tokens") for e in ranked) else ""
        )
        + '<select id="lb-sort">'
        f'<option value="score:-1">Sort: {"Total Points" if has_points else ("Overall (No Vision)" if has_vision else "Overall Score")} ↓</option>'
        f'{extra_sort_opts}'
        '<option value="eff:-1">Sort: Token-Efficiency ↓</option>'
        '<option value="fmt:-1">Sort: Format Accuracy ↓</option>'
        '<option value="tok:1">Sort: Mean Tokens ↑</option>'
        '<option value="cut:1">Sort: Cutoffs ↑</option>'
        '<option value="date:-1">Sort: Newest ↓</option>'
        '</select>'
        '<label><input type="checkbox" id="lb-pareto"> Pareto only</label>'
        f'{oc_filter_html}'
        '</div>',
        '<div class="lb-tbl-panel" id="lb-panel-table">'
        f'<div class="table-wrap"><table id="lb-table"><thead><tr>{"".join(th_cols)}</tr></thead><tbody>',
    ]

    def _hm_td(acc):
        if acc is None:
            return '<td class="hm-td hm-na">—</td>'
        p = float(acc) * 100.0
        cls = "hm-4" if p >= 95 else ("hm-3" if p >= 70 else ("hm-2" if p >= 45 else ("hm-1" if p > 0 else "hm-0")))
        return f'<td class="hm-td {cls}">{p:.0f}</td>'

    cfg_blocks = []
    safe_json_entries = []
    for i, (e, is_p, ocm, (txt_sc, unb_sc, vis_sc, txt_ref)) in enumerate(zip(ranked, flags, oc_metas, tv_tuples), 1):
        ov = e["overall"]
        ci = e.get("_config_info") or {"has_config": False, "status": "missing", "flags": [], "notes": [], "sha256": None, "path": None}
        c_status = ci["status"]
        c_badge = render_config_badge(ci)
        block = render_config_block(f"{e['model']} · {e['quantization']} · {e['label']}", ci, e.get("_config_yaml"))
        if block:
            cfg_blocks.append(block)
        rcls = f" rank-{i}" if i <= 3 else ""
        oc_cls = " is-oc" if ocm["is_oc"] else ""
        is_local = str(e.get("quantization") or "").upper() != "API"
        loc_badge = ' <span class="loc-badge">LOCAL</span>' if is_local else ""
        ver_txt = str(e.get("suite_version") or default_ver_lbl)
        cap_txt = str(e["max_tokens"]) if e["max_tokens"] else "no cap"
        cap_short = _fmt_cap_short(e.get("max_tokens"))
        cap_badge = _cap_pill_html(e.get("max_tokens"), int(ov.get("cutoffs") or 0))
        eff_val = infer_reasoning_effort(
            explicit=e.get("reasoning_effort"),
            cfg_info=ci,
            model=e.get("model"),
            quantization=e.get("quantization"),
            label=e.get("label"),
            notes=e.get("notes"),
        )
        eff_badge = _effort_pill_html(eff_val)
        samp_val = e.get("sampling") or extract_sampling(cfg_info=ci, notes=e.get("notes"))
        eff_search = f" think:{eff_val} effort:{eff_val} {eff_val}" if eff_val else ""
        cap_search = f" cap capped cap:{cap_short} {cap_short} {e['max_tokens']}" if cap_short else " nocap uncapped"
        search_txt = f"{e['model']} {e['quantization']} {e['label']} {e['backend']} {e['hardware']} {e['suite']} {ver_txt} {ocm['tag']}{eff_search}{cap_search}".lower()
        p_badge = '<span class="pill accent">PARETO</span>' if is_p else '<span class="pill">dominated</span>'
        fmt_val = ov.get("format_accuracy")
        fmt_num = float(fmt_val) if isinstance(fmt_val, (int, float)) and not isinstance(fmt_val, bool) else None
        ks_val = ov.get("mean_kernel_speedup")
        ks_num = float(ks_val) if isinstance(ks_val, (int, float)) and not isinstance(ks_val, bool) else None
        primary_sc = txt_sc if has_vision else float(ov["overall_score"])
        sc_pct = max(0.0, min(100.0, primary_sc))
        ref_n = int(ov.get("refusals") or 0)
        ref_badge = f' <span class="pill warn" title="Tasks refused or blocked by provider content safety filter">{ref_n} refused</span>' if ref_n > 0 else ""

        extra_tds = []
        if show_noref_col:
            if txt_ref > 0:
                extra_tds.append(
                    f'<td><div class="lb-score-col"><span class="lb-noref-hi">{unb_sc:.2f}%</span>'
                    f'<span class="lb-score-bar noref"><span style="width:{max(0.0, min(100.0, unb_sc)):.1f}%"></span></span>'
                    f'<span class="lb-noref-sub">+{unb_sc - primary_sc:.1f}% ({txt_ref} ref)</span></div></td>'
                )
            else:
                extra_tds.append(f'<td><span class="lb-noref-same">{unb_sc:.2f}%</span></td>')
        if has_vision:
            if vis_sc is not None:
                vcls = "v-hi" if vis_sc >= 50 else ("v-mid" if vis_sc > 0 else "v-zero")
                extra_tds.append(f'<td><span class="vpill {vcls}">{vis_sc:.0f}%</span></td>')
            else:
                extra_tds.append('<td class="hm-na">—</td>')
        if has_kernel:
            if ks_num is not None:
                kpct = max(2.0, min(100.0, (ks_num / max_kernel) * 100.0))
                extra_tds.append(
                    f'<td><div class="lb-score-col"><span class="lb-kval">{ks_num:.2f}×</span>'
                    f'<span class="lb-score-bar kern"><span style="width:{kpct:.1f}%"></span></span></div></td>'
                )
            else:
                extra_tds.append('<td class="hm-na">—</td>')
        lang_data_attrs = ""
        if has_langs:
            lmap = e.get("languages") or {}
            for lk in lang_cols:
                ld = lmap.get(lk)
                lacc = (ld.get("mean_points") / 100.0 if (has_points and ld.get("mean_points") is not None) else ld.get("accuracy")) if isinstance(ld, dict) else None
                lang_data_attrs += f' data-lang-{lk}="{lacc if lacc is not None else -1}"'
                extra_tds.append(_hm_td(lacc))

        if has_points:
            e_tp = ov.get("total_points")
            if e_tp is None:
                e_tp = (float(ov["overall_score"]) / 100.0) * max_pts_suite
            e_mp = int(ov.get("max_points") or max_pts_suite)
            sc_disp_html = f'<strong>{float(e_tp):,.1f}</strong> <span class="muted">/ {e_mp:,}</span>'
        else:
            sc_disp_html = f'<strong>{_num(primary_sc)}%</strong>'

        body.append(
            f'<tr class="lb-row-click{oc_cls}" data-idx="{i - 1}" tabindex="0" data-search="{escape(search_txt)}" data-suite="{escape(e["suite"])}" '
            f'data-quant="{escape(e["quantization"])}" data-backend="{escape(e["backend"])}" '
            f'data-cfg="{escape(c_status)}" data-hascfg="{"1" if ci.get("has_config") else "0"}" '
            f'data-local="{"1" if is_local else "0"}" '
            f'data-pareto="{"1" if is_p else "0"}" data-oc="{"1" if ocm["is_oc"] else "0"}" data-model="{escape(e["model"].lower())}" '
            f'data-score="{primary_sc}" data-noref="{unb_sc}" data-allscore="{ov["overall_score"]}" data-text="{txt_sc}" '
            f'data-vision="{vis_sc if vis_sc is not None else -1}" '
            f'data-kernel="{ks_num if ks_num is not None else -1}" '
            f'data-eff="{ov["token_efficiency_score"]}" '
            f'data-fmt="{fmt_num if fmt_num is not None else -1}" '
            f'data-tok="{ov["mean_completion_tokens"]}" data-cut="{ov["cutoffs"]}" '
            f'data-date="{escape(str(e["date"]))}"{lang_data_attrs}>'
            f'<td><span class="rank-badge{rcls}">{i}</span></td>'
            f'<td class="left"><div class="lb-model-cell">'
            f'<div class="lb-model-top"><strong>{escape(e["model"])}</strong>{loc_badge}{eff_badge}{cap_badge}{_oc_pill_html(ocm)}{_delta_pill_html(ocm)}{ref_badge}</div>'
            f'<div class="lb-model-sub"><span class="quant-tag">{escape(ocm["base_quant"])}</span>'
            f'<span>{escape(e["backend"])} · {escape(e["hardware"])}</span>'
            f'<span>· {escape(e["suite"])} [{escape(ver_txt)}] ({escape(cap_txt)})</span></div>'
            f'</div></td>'
            f'<td><div class="lb-score-col">{sc_disp_html}'
            f'<span class="lb-score-bar{oc_cls}"><span style="width:{sc_pct:.1f}%"></span></span></div></td>'
            f'{"".join(extra_tds)}'
            f'<td>{_pct(fmt_num) if fmt_num is not None else "—"}</td>'
            f'<td><span class="eff-chip">{_num(ov["token_efficiency_score"])}</span></td>'
            f'<td title="{_num(ov["mean_completion_tokens"], 1)} tokens">{escape(_fmt_tok_short(ov["mean_completion_tokens"]))}</td>'
            f'<td>{ov["cutoffs"]}/{ov["n"]}</td>'
            f'<td>{c_badge}</td>'
            f'<td>{p_badge}</td>'
            f'<td>{escape(str(e["date"]))}</td></tr>'
        )
        item = {k: v for k, v in e.items() if k != "_config_yaml"}
        item["_idx"] = i - 1
        item["_pareto"] = bool(is_p)
        item["_oc"] = dict(ocm)
        item["_text_score"] = txt_sc
        item["_noref_score"] = unb_sc
        item["_vision_score"] = vis_sc
        item["_txt_refusals"] = txt_ref
        if eff_val:
            item["_effort"] = eff_val
        if samp_val:
            item["_sampling"] = samp_val
        if e.get("_config_yaml"):
            item["_config_text"] = e["_config_yaml"]
        safe_json_entries.append(item)
    if not ranked:
        body.append(f'<tr><td colspan="{total_cols}" class="empty">No results submitted yet. Open a PR adding a JSON file to <code>results/</code>!</td></tr>')
    body.extend([
        '</tbody></table></div></div>',
        '<div class="lb-dyn-panel hidden" id="lb-panel-dyn"></div>',
        '<div id="lb-chart" style="display:none"></div>',
    ])
    if cfg_blocks:
        body.append(f'<details><summary>Engine Configs (YAML / TOML / ENV) ({len(cfg_blocks)})</summary>' + "".join(cfg_blocks) + "</details>")

    aa_domain_meta = {
        name: _aa_domain_metadata(name)
        for entry in ranked
        for name in (entry.get("domains") or {})
    }
    lb_js = _LB_JS.replace(
        "__AA_PROVIDER_COLORS__", json.dumps(AA_PROVIDER_COLORS, sort_keys=True)
    ).replace(
        "__AA_DOMAIN_META__", json.dumps(aa_domain_meta, sort_keys=True).replace("</", "<\\/")
    )
    raw = json.dumps(safe_json_entries, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    detail_modal = (
        '<div class="pr-backdrop lb-detail-backdrop" id="lb-detail-backdrop" aria-hidden="true">'
        '<div class="pr-dialog lb-detail-dialog" id="lb-detail-dialog" role="dialog" aria-modal="true" aria-labelledby="lb-detail-title">'
        '<div class="pr-head"><div><h3 id="lb-detail-title">Benchmark Details</h3>'
        '<div class="lb-detail-badges" id="lb-detail-badges"></div></div>'
        '<button type="button" class="pr-close" id="lb-detail-close" aria-label="Close">&times;</button></div>'
        '<div id="lb-detail-body"></div>'
        '</div></div>'
    )
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f'<title>{escape(page_title)}</title>\n'
        f"<style>{_CSS}{_LB_EXTRA_CSS}</style>\n</head>\n<body>\n{nav}\n<div class=\"wrap\">\n"
        + "\n".join(body) +
        f'\n<footer>microBenchmark Leaderboard · Click any entry for full details · Switch views above ({"Benchmark Bars / Table" if has_points else "Table / Podium &amp; Cards / Score Bars / Category Matrix / Benchmark Bars"}) · Submit results via Pull Request at <a href="{escape(repo_url)}">{escape(repo_url)}</a></footer>\n'
        f"</div>\n{detail_modal}\n"
        f'<script type="application/json" id="opencast-leaderboard-data">{raw}</script>\n'
        f"<script>{_THEME_JS}{lb_js}</script>\n"
        "</body>\n</html>\n"
    )
