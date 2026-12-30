"""Paired reports and verified on-policy examples."""
import random
from collections import defaultdict
from math import comb, isfinite
from statistics import mean

from .cases import digest, dump
from .dataset import load_manifest, write
from .runner import is_refusal_row, load_runs


def rate(values):
    values = list(values)
    return round(mean(values), 6) if values else None


def groups(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def checked(path):
    runs = load_runs(path)
    config = next(iter(runs.values()))["config"]
    if len(runs) != config["total"]:
        raise ValueError(f"incomplete run, got {len(runs)} of {config['total']}. Resume first.")
    if any(digest(row["config"]) != row["run_id"] for row in runs.values()):
        raise ValueError("configuration mismatch")
    return runs, config


def reliability(rows):
    """Unbiased all-k probability per prompt. An episode is one Bernoulli trial."""
    prompts = groups(rows, lambda r: r["id"])
    if not prompts:
        raise ValueError("empty sampling panel")
    seeds = {row["sample_seed"] for row in rows}
    n = len(seeds)
    if any(len(group) != n or {r["sample_seed"] for r in group} != seeds
           for group in prompts.values()):
        raise ValueError("need the same unique seeds for each prompt")
    hits = {key: sum(r["ok"] for r in group) for key, group in prompts.items()}
    levels = sorted({1, n, *(2**i for i in range(1, n.bit_length()))})
    return dict(prompts=len(prompts), samples=n,
                all_k={str(k): rate(comb(c, k)/comb(n, k) for c in hits.values()) for k in levels},
                mixed_ids=sorted(key for key, c in hits.items() if 0 < c < n))


def _row_points(r):
    """Return continuous 0..100 points for a single evaluated task row."""
    if r.get("cutoff") or r.get("error"):
        return 0.0
    raw = r.get("score")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and isfinite(raw):
        return max(0.0, min(100.0, float(raw)))
    for s in reversed(r.get("steps") or ()):
        ex = s.get("exec")
        if isinstance(ex, dict):
            es = ex.get("score")
            if isinstance(es, (int, float)) and not isinstance(es, bool) and isfinite(es):
                return max(0.0, min(100.0, float(es)))
            break
    return 100.0 if r.get("ok") else 0.0


def _has_continuous_scores(rows):
    for r in rows:
        raw = r.get("score")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and isfinite(raw):
            return True
        for s in reversed(r.get("steps") or ()):
            ex = s.get("exec")
            if isinstance(ex, dict):
                es = ex.get("score")
                if isinstance(es, (int, float)) and not isinstance(es, bool) and isfinite(es):
                    return True
                break
    return False


def scores(rows):
    twins = groups(rows, lambda r: (r["pair"], r["sample_seed"]))
    pairs = [all(r["ok"] for r in twin) for twin in twins.values()
             if len(twin) == 2 and {r["variant"] for r in twin} == {0, 1}]
    summary = dict(n=len(rows), accuracy=rate(r["ok"] for r in rows),
                   pair_accuracy=rate(pairs), pairs=len(pairs),
                   cutoffs=sum(r["cutoff"] for r in rows),
                   mean_wall_s=rate(r["wall_s"] for r in rows))
    completed = [r for r in rows if not r["cutoff"]]
    summary["completed_n"] = len(completed)
    summary["completed_accuracy"] = rate(r["ok"] for r in completed)
    if any("format_ok" in r for r in rows):
        summary["format_accuracy"] = rate(r.get("format_ok", r["ok"]) for r in rows)
    if any("content_ok" in r for r in rows):
        summary["content_accuracy"] = rate(r.get("content_ok", r["ok"]) for r in rows)
    cfg = rows[0].get("config", {}) if rows else {}
    sampled = cfg.get("temperature", 0) > 0 and len(cfg.get("seeds", ())) > 1
    if sampled:
        summary["reliability"] = reliability(rows)
    steps = [s for r in rows for s in r["steps"]]
    checks = {k for s in steps for k in s.get("checks", {})}
    if checks:
        summary["prose_constraints"] = {k: rate(s["checks"][k] for s in steps if k in s.get("checks", {}))
                                         for k in sorted(checks)}
    judged = [s["judge"] for s in steps if "judge" in s]
    if judged:
        summary["judge_pass_rate"] = rate(j["pass"] for j in judged)
        summary["judge_mean_score"] = rate(j["score"] for j in judged)
    # Estimate missing completion_tokens ONLY on loop_guard-aborted SSE turns using run median tok/s
    tps_samples = [
        float(s["usage"]["completion_tokens"]) / float(s["sec"])
        for s in steps
        if isinstance((s.get("usage") or {}).get("completion_tokens"), int)
        and isinstance(s.get("sec"), (int, float))
        and float(s["sec"]) > 0.1
    ]
    median_tps = sorted(tps_samples)[len(tps_samples) // 2] if tps_samples else 0.0
    for metric in ("prompt_tokens", "completion_tokens"):
        counts = []
        all_ok = True
        for s in steps:
            v = (s.get("usage") or {}).get(metric)
            if isinstance(v, int):
                counts.append(v)
            elif metric == "completion_tokens" and s.get("finish") == "loop_guard" and median_tps > 0.0:
                est = max(1, int(round(float(s.get("sec") or 0.0) * median_tps)))
                counts.append(est)
            elif metric == "prompt_tokens" and s.get("finish") == "loop_guard":
                counts.append(0)
            elif s.get("finish") in ("content_filter", "safety", "refusal", "error"):
                counts.append(0)
            else:
                all_ok = False
                break
        if counts and all_ok:
            summary[metric] = sum(counts)
            summary["peak_" + metric] = max(counts)
        else:
            summary[metric] = None
    long = [r for r in rows if r["turns"] > 1 and r.get("kind") not in ("tool_recovery", "tool_chain", "agent_repo")]
    if long:
        def segment(r, late):
            n = r["turns"]//4
            offset = r["turns"]-n if late else 0
            return sum(s["ok"] for s in r["steps"][offset:offset+n])/n

        summary["horizon"] = dict(
            episodes=len(long), perfect=rate(r["ok"] for r in long),
            mean_step_accuracy=rate(r["step_accuracy"] for r in long),
            first_quarter=rate(segment(r, False) for r in long),
            last_quarter=rate(segment(r, True) for r in long),
            mean_correct_prefix=rate((r["first_failure"] or r["turns"]+1)-1 for r in long),
            disturbed_step=rate(s["ok"] for r in long for s in r["steps"] if s["disturbance"]),
            recovery_after_miss=rate(z["ok"] for r in long for a, z in zip(r["steps"], r["steps"][1:])
                                     if not a["ok"] and a["finish"] != "length"),
            mean_build_or_repair_completion=rate(r["completion"] for r in long if r["completion"] is not None),
            survival={str(n): rate(r["first_failure"] is None or r["first_failure"] > n
                                    for r in long if r["turns"] >= n)
                      for n in (4, 8, 16, 32, 64, 128, 256) if any(r["turns"] >= n for r in long)})
        if sampled:
            summary["horizon"]["reliability"] = reliability(long)
    for metric in ("item_accuracy", "first_items", "last_items"):
        if any(metric in r for r in rows):
            summary[metric] = rate(r[metric] for r in rows if metric in r)
    tm_steps = [s["tool_metrics"] for r in rows for s in r.get("steps", []) if s.get("tool_metrics")]
    if tm_steps:
        par = [t["parallel_ok"] for t in tm_steps if t.get("parallel_ok") is not None]
        summary["tool_metrics"] = {
            "tool_steps": len(tm_steps),
            "name_acc": rate(t["tool_name_ok"] for t in tm_steps),
            "args_acc": rate(t["tool_args_ok"] for t in tm_steps),
            "no_hallucinated_rate": rate(t["no_hallucinated_tools"] for t in tm_steps),
            "parallel_ok": rate(par) if par else None,
        }
    exec_fracs = []
    kernel_speedups = []
    for r in rows:
        for s in reversed(r.get("steps", [])):
            ex = s.get("exec")
            if isinstance(ex, dict) and ex.get("total", 0) > 0 and not ex.get("skipped"):
                exec_fracs.append(float(ex.get("passed", 0)) / float(ex["total"]))
                if not isinstance(ex.get("speedup"), bool) and isinstance(ex.get("speedup"), (int, float)) and isfinite(ex["speedup"]):
                    kernel_speedups.append(float(ex["speedup"]))
                break
    if exec_fracs:
        summary["test_pass_rate"] = rate(exec_fracs)
    if kernel_speedups:
        summary["mean_kernel_speedup"] = round(mean(kernel_speedups), 3)
    if rows and _has_continuous_scores(rows):
        by_id = groups(rows, lambda r: r["id"])
        per_task_pts = [mean(_row_points(r) for r in grp) for grp in by_id.values()]
        total_pts = round(sum(per_task_pts), 1)
        max_pts = len(by_id) * 100
        mean_pts = round(total_pts / max(1, len(by_id)), 2)
        summary["scoring_mode"] = "points"
        summary["total_points"] = total_pts
        summary["max_points"] = max_pts
        summary["mean_points"] = mean_pts
    lg_aborts = sum(1 for r in rows if any(s.get("finish") == "loop_guard" for s in r.get("steps", [])))
    if lg_aborts:
        summary["loop_guards"] = lg_aborts
    refusals = sum(1 for r in rows if is_refusal_row(r))
    if refusals:
        summary["refusals"] = refusals
    return summary


TOKEN_REF = 1024.0


def token_efficiency(score_0_100, mean_tokens, ref_tokens=TOKEN_REF):
    """Bounded [0, 100] efficiency score: higher score and fewer tokens both win.

    Zero-accuracy outputs always score 0, so empty/tiny answers cannot game it.
    """
    if score_0_100 is None or mean_tokens is None or mean_tokens < 0:
        return None
    return round(float(score_0_100) / (1.0 + float(mean_tokens) / float(ref_tokens)), 2)


def pareto_relation(base_score, base_tok, cand_score, cand_tok):
    """Classify candidate vs baseline on (maximize score, minimize mean tokens)."""
    if any(v is None for v in (base_score, base_tok, cand_score, cand_tok)):
        return None
    eps = 1e-9
    better_or_eq_s = cand_score >= base_score - eps
    better_or_eq_t = cand_tok <= base_tok + eps
    strict_s = cand_score > base_score + eps
    strict_t = cand_tok < base_tok - eps
    if better_or_eq_s and better_or_eq_t and (strict_s or strict_t):
        return "dominates"
    if cand_score <= base_score + eps and cand_tok >= base_tok - eps and (cand_score < base_score - eps or cand_tok > base_tok + eps):
        return "dominated"
    if not (strict_s or strict_t) and abs(cand_score - base_score) <= eps and abs(cand_tok - base_tok) <= eps:
        return "tie"
    return "tradeoff"


def _attach_composite_scores(summary, rows):
    """Compute task-weighted Overall Score (0..100) and Token Efficiency Score."""
    is_pts = summary.get("scoring_mode") == "points"
    if any("category" in r for r in rows):
        buckets = groups(rows, lambda r: r.get("category", "core"))
        if is_pts:
            summary["category_macro"] = rate(mean(_row_points(r) / 100.0 for r in grp) for grp in buckets.values())
        else:
            summary["category_macro"] = rate(mean(r["ok"] for r in grp) for grp in buckets.values())
    if is_pts and summary.get("mean_points") is not None:
        overall_score = round(float(summary["mean_points"]), 2)
    else:
        acc = float(summary.get("accuracy") or 0.0)
        overall_score = round(100.0 * acc, 2)
    summary["overall_score"] = overall_score
    total_tok = summary.get("completion_tokens")
    if isinstance(total_tok, int) and summary["n"] > 0:
        mean_tok = round(total_tok / summary["n"], 2)
        summary["mean_completion_tokens"] = mean_tok
        summary["token_efficiency_score"] = token_efficiency(overall_score, mean_tok)
    else:
        summary["mean_completion_tokens"] = None
        summary["token_efficiency_score"] = None


def report(path):
    runs, config = checked(path)
    rows = list(runs.values())
    summary = scores(rows)
    per_domain = {d: scores(group) for d, group in groups(rows, lambda r: r["domain"]).items()}
    summary["domain_macro"] = rate(m["accuracy"] for m in per_domain.values())
    _attach_composite_scores(summary, rows)
    out = dict(config=config, overall=summary,
               domains=per_domain,
               target_routes={d: scores(group) for d, group in groups(rows, lambda r: r["route"]).items()})
    if any("category" in r for r in rows):
        out["categories"] = {c: scores(group) for c, group in groups(rows, lambda r: r.get("category", "core")).items()}
    lang_rows = [r for r in rows if r.get("language")]
    if lang_rows:
        out["languages"] = {lg: scores(group) for lg, group in groups(lang_rows, lambda r: r["language"]).items()}
    if any("tier" in r for r in rows):
        t_groups = groups(rows, lambda r: r.get("tier", "core"))
        if len(t_groups) > 1:
            out["tiers"] = {t: scores(group) for t, group in t_groups.items()}
    return out


def paired(a, b, keys):
    if not keys:
        return None
    wins = [k for k in keys if b[k]["ok"] and not a[k]["ok"]]
    losses = [k for k in keys if a[k]["ok"] and not b[k]["ok"]]
    count = sum(a[k]["ok"] for k in keys)
    return dict(n=len(keys), baseline=round(count/len(keys), 6), candidate=rate(b[k]["ok"] for k in keys),
                gains=len(wins), losses=len(losses), stable_pass=count-len(losses),
                stable_fail=len(keys)-count-len(wins), delta=round((len(wins)-len(losses))/len(keys), 6),
                regression_rate=round(len(losses)/count, 6) if count else None,
                recovery_rate=round(len(wins)/(len(keys)-count), 6) if count<len(keys) else None,
                step_delta=rate(b[k]["step_accuracy"]-a[k]["step_accuracy"] for k in keys),
                losses_by_id=losses, gains_by_id=wins)


def matched_completed(a, b, keys):
    """Compare only items where NEITHER baseline NOR candidate hit a token cutoff."""
    both = [k for k in keys if not a[k]["cutoff"] and not b[k]["cutoff"]]
    return paired(a, b, both)


def compare(baseline, candidate):
    a, left = checked(baseline)
    b, right = checked(candidate)
    if a.keys() != b.keys() or any(
        left.get(k) != right.get(k)
        for k in (set(left) | set(right))
        if k not in ("label", "model")
    ):
        raise ValueError("paired runs require identical manifest, seeds and sampling settings")
    keys = sorted(a)
    out = paired(a, b, keys)
    mc = matched_completed(a, b, keys)
    # Resample entire twin pairs, including all their seeds, within each domain.
    strata = []
    rng = random.Random(4201)
    per_domain = {}
    for domain, ks in groups(keys, lambda k: a[k]["domain"]).items():
        dom_res = paired(a, b, ks)
        dom_mc = matched_completed(a, b, ks)
        dom_res["matched_completed_n"] = dom_mc["n"] if dom_mc else 0
        dom_res["matched_completed_delta"] = dom_mc["delta"] if dom_mc else None
        per_domain[domain] = dom_res
        clusters = groups(ks, lambda k: a[k]["pair"])
        strata.append([sum(int(b[k]["ok"])-int(a[k]["ok"]) for k in cluster)
                       for cluster in clusters.values()])
    out["clusters"] = sum(map(len, strata))
    out["delta_ci95"] = None
    # Stratified bootstrap requires at least 20 clusters total and >= 2 clusters per domain
    # (a single-cluster domain has zero within-stratum variance). For 1000 draws indexed 0..999,
    # indices (25, 974) give symmetric 25-draw tails on each side.
    if out["clusters"] >= 20 and min(map(len, strata)) >= 2:
        deltas = sorted(sum(sum(rng.choices(ds, k=len(ds))) for ds in strata)/len(keys)
                        for _ in range(1000))
        out["delta_ci95"] = [round(deltas[i], 6) for i in (25, 974)]
    out["cutoff_delta"] = sum(int(b[k]["cutoff"])-int(a[k]["cutoff"]) for k in keys)
    if any("content_ok" in a[k] for k in keys) and any("content_ok" in b[k] for k in keys):
        out["content_delta"] = rate(int(b[k].get("content_ok", b[k]["ok"])) - int(a[k].get("content_ok", a[k]["ok"])) for k in keys)
    comp_a = [a[k]["ok"] for k in keys if not a[k]["cutoff"]]
    comp_b = [b[k]["ok"] for k in keys if not b[k]["cutoff"]]
    if comp_a and comp_b:
        out["completed_delta"] = round(mean(comp_b) - mean(comp_a), 6)
    base_metrics = scores(list(a.values()))
    cand_metrics = scores(list(b.values()))
    _attach_composite_scores(base_metrics, list(a.values()))
    _attach_composite_scores(cand_metrics, list(b.values()))
    out["baseline_overall_score"] = base_metrics["overall_score"]
    out["candidate_overall_score"] = cand_metrics["overall_score"]
    out["overall_score_delta"] = round(cand_metrics["overall_score"] - base_metrics["overall_score"], 2)
    out["baseline_token_efficiency"] = base_metrics["token_efficiency_score"]
    out["candidate_token_efficiency"] = cand_metrics["token_efficiency_score"]
    if base_metrics["token_efficiency_score"] is not None and cand_metrics["token_efficiency_score"] is not None:
        out["token_efficiency_delta"] = round(
            cand_metrics["token_efficiency_score"] - base_metrics["token_efficiency_score"], 2
        )
    out["pareto_status"] = pareto_relation(
        base_metrics["overall_score"], base_metrics["mean_completion_tokens"],
        cand_metrics["overall_score"], cand_metrics["mean_completion_tokens"],
    )
    tok_a = base_metrics.get("completion_tokens")
    tok_b = cand_metrics.get("completion_tokens")
    if isinstance(tok_a, int) and isinstance(tok_b, int):
        out["token_delta"] = tok_b - tok_a
        out["token_delta_frac"] = round((tok_b - tok_a) / tok_a, 6) if tok_a > 0 else None
        wins_a = sum(a[k]["ok"] for k in keys)
        wins_b = sum(b[k]["ok"] for k in keys)
        out["baseline_tokens_per_solve"] = round(tok_a / wins_a, 2) if wins_a > 0 else None
        out["candidate_tokens_per_solve"] = round(tok_b / wins_b, 2) if wins_b > 0 else None
    out["matched_completed_n"] = mc["n"] if mc else 0
    out["matched_completed_delta"] = mc["delta"] if mc else None
    out["earlier_failure_ids"] = [k for k in keys if a[k]["turns"] > 1 and
                                  (b[k]["first_failure"] or b[k]["turns"]+1) <
                                  (a[k]["first_failure"] or a[k]["turns"]+1)]
    res = dict(baseline=left["label"], candidate=right["label"], overall=out,
               all_items=out, matched_completed=mc, domains=per_domain,
               baseline_metrics=base_metrics, candidate_metrics=cand_metrics)
    if any("category" in a[k] for k in keys):
        per_cat = {}
        for cat, ks in sorted(groups(keys, lambda k: a[k].get("category", "core")).items()):
            cat_ai = paired(a, b, ks)
            cat_mc = matched_completed(a, b, ks)
            cat_ai["matched_completed_n"] = cat_mc["n"] if cat_mc else 0
            cat_ai["matched_completed_delta"] = cat_mc["delta"] if cat_mc else None
            cat_ai["cutoff_delta"] = sum(int(b[k]["cutoff"]) - int(a[k]["cutoff"]) for k in ks)
            ct_a = scores([a[k] for k in ks]).get("completion_tokens")
            ct_b = scores([b[k] for k in ks]).get("completion_tokens")
            if isinstance(ct_a, int) and isinstance(ct_b, int):
                cat_ai["token_delta"] = ct_b - ct_a
                cat_ai["token_delta_frac"] = round((ct_b - ct_a) / ct_a, 6) if ct_a > 0 else None
            per_cat[cat] = dict(all_items=cat_ai, matched_completed=cat_mc)
        res["categories"] = per_cat
    return res


def format_compare_table(comparison):
    """Render a side-by-side 2-column table: All-Items vs. Matched-Completed (+ per category)."""
    ai = comparison["all_items"]
    mc = comparison["matched_completed"]

    def fmt_pct(v):
        return "-" if v is None else f"{100.0 * v:.2f}%"

    def fmt_signed(v):
        return "-" if v is None else f"{100.0 * v:+.2f} pp"

    def col(block, key, fmt):
        return "-" if block is None else fmt(block.get(key))

    rows = [
        ("n", str(ai["n"]), col(mc, "n", str)),
        (comparison["baseline"], fmt_pct(ai["baseline"]), col(mc, "baseline", fmt_pct)),
        (comparison["candidate"], fmt_pct(ai["candidate"]), col(mc, "candidate", fmt_pct)),
        ("delta", fmt_signed(ai["delta"]), col(mc, "delta", fmt_signed)),
        ("gains / losses", f"+{ai['gains']} / -{ai['losses']}",
         "-" if mc is None else f"+{mc['gains']} / -{mc['losses']}"),
        ("regression_rate", fmt_pct(ai["regression_rate"]), col(mc, "regression_rate", fmt_pct)),
        ("recovery_rate", fmt_pct(ai["recovery_rate"]), col(mc, "recovery_rate", fmt_pct)),
    ]
    w0 = max(len("Metric"), *(len(r[0]) for r in rows))
    w1 = max(len("All-Items"), *(len(r[1]) for r in rows))
    w2 = max(len("Matched-Completed"), *(len(r[2]) for r in rows))
    sep = f"+-{'-' * w0}-+-{'-' * w1}-+-{'-' * w2}-+"
    lines = [
        sep,
        f"| {'Metric'.ljust(w0)} | {'All-Items'.rjust(w1)} | {'Matched-Completed'.rjust(w2)} |",
        sep,
    ]
    for label, v_all, v_mc in rows:
        lines.append(f"| {label.ljust(w0)} | {v_all.rjust(w1)} | {v_mc.rjust(w2)} |")
    lines.append(sep)
    if "token_delta" in ai:
        frac = "-" if ai.get("token_delta_frac") is None else f"{100.0 * ai['token_delta_frac']:+.2f}%"
        lines.append(
            f"Tokens: delta={ai['token_delta']:+d} ({frac}) | cutoffs_delta={ai['cutoff_delta']:+d} "
            f"| tok/solve: {ai.get('baseline_tokens_per_solve')} -> {ai.get('candidate_tokens_per_solve')}"
        )
    else:
        lines.append(f"Cutoffs delta: {ai['cutoff_delta']:+d}")
    if "overall_score_delta" in ai:
        eff_txt = (
            "-"
            if (
                ai.get("baseline_token_efficiency") is None
                or ai.get("candidate_token_efficiency") is None
                or "token_efficiency_delta" not in ai
            )
            else f"{ai['baseline_token_efficiency']:.2f} -> {ai['candidate_token_efficiency']:.2f} ({ai['token_efficiency_delta']:+.2f})"
        )
        lines.append(
            f"Scores: Gesamt={ai['baseline_overall_score']:.2f} -> {ai['candidate_overall_score']:.2f} "
            f"({ai['overall_score_delta']:+.2f}) | Token-Efficiency={eff_txt} | Pareto={ai.get('pareto_status') or '-'}"
        )
    cats = comparison.get("categories")
    if cats:
        cat_rows = []
        for cat, block in sorted(cats.items()):
            cai, cmc = block["all_items"], block["matched_completed"]
            ai_txt = f"{fmt_signed(cai['delta'])} (n={cai['n']}, +{cai['gains']}/-{cai['losses']})"
            mc_txt = ("-" if cmc is None
                      else f"{fmt_signed(cmc['delta'])} (n={cmc['n']}, +{cmc['gains']}/-{cmc['losses']})")
            tok_txt = "-" if "token_delta" not in cai else f"{cai['token_delta']:+d}"
            cat_rows.append((cat, ai_txt, mc_txt, f"{cai['cutoff_delta']:+d}", tok_txt))
        cw0 = max(len("Category"), *(len(r[0]) for r in cat_rows))
        cw1 = max(len("All-Items"), *(len(r[1]) for r in cat_rows))
        cw2 = max(len("Matched-Completed"), *(len(r[2]) for r in cat_rows))
        cw3 = max(len("CutΔ"), *(len(r[3]) for r in cat_rows))
        cw4 = max(len("TokΔ"), *(len(r[4]) for r in cat_rows))
        csep = f"+-{'-' * cw0}-+-{'-' * cw1}-+-{'-' * cw2}-+-{'-' * cw3}-+-{'-' * cw4}-+"
        lines.extend([
            "",
            csep,
            f"| {'Category'.ljust(cw0)} | {'All-Items'.rjust(cw1)} | {'Matched-Completed'.rjust(cw2)} | {'CutΔ'.rjust(cw3)} | {'TokΔ'.rjust(cw4)} |",
            csep,
        ])
        for c0, c1, c2, c3, c4 in cat_rows:
            lines.append(
                f"| {c0.ljust(cw0)} | {c1.rjust(cw1)} | {c2.rjust(cw2)} | {c3.rjust(cw3)} | {c4.rjust(cw4)} |"
            )
        lines.append(csep)
    return "\n".join(lines)


ALLOWED_MINE_SPLITS = ("train", "extreme_cal")


def mine(manifest, traces, output, *, include_cutoffs=False, min_length_ratio=None):
    """Match good and bad answers to the exact same visible prefix across seeds.

    Restricted to `train` and `extreme_cal` manifests so holdout suites (`extreme`,
    `holdout`, `eval`) can never leak into control-vector extraction.
    """
    cases = load_manifest(manifest)
    bad_splits = sorted({c["split"] for c in cases if c["split"] not in ALLOWED_MINE_SPLITS})
    if bad_splits:
        raise ValueError(
            f"mining is restricted to {', '.join(ALLOWED_MINE_SPLITS)} manifests (got {', '.join(bad_splits)})"
        )
    if min_length_ratio is not None and (not isfinite(min_length_ratio) or min_length_ratio <= 1.0):
        raise ValueError("min_length_ratio must be a finite number > 1.0")
    runs, config = checked(traces)
    if config["manifest"] != digest(cases):
        raise ValueError("wrong training manifest")
    by_id = {c["id"]: c for c in cases}
    buckets = {}

    def step_tokens(step):
        usage = step.get("usage") or {}
        tok = usage.get("completion_tokens")
        return int(tok) if isinstance(tok, (int, float)) and tok >= 0 else None

    for key in sorted(runs):
        row = runs[key]
        case = by_id[row["id"]]
        if case["kind"] == "rubric":
            continue
        prefix = []
        for i, step in enumerate(row["steps"]):
            prefix.append({"role": "user", "content": step["user"]})
            finish = step.get("finish")
            has_body = bool(step.get("answer") or step.get("calls"))
            tok = step_tokens(step)
            if has_body and (finish != "length" or include_cutoffs):
                h = (row["id"], i, digest(prefix))
                data = buckets.setdefault(
                    h,
                    dict(
                        id=row["id"],
                        domain=row["domain"],
                        category=row.get("category", "core"),
                        split=case["split"],
                        turn=i + 1,
                        messages=list(prefix),
                        tools=case.get("tools"),
                        label=config["label"],
                        _goods=[],
                        _bads=[],
                        _cutoffs=[],
                    ),
                )
                cand = dict(
                    content=step.get("answer", ""),
                    tool_calls=step.get("calls") or [],
                    seed=row["sample_seed"],
                    finish=finish,
                    completion_tokens=tok,
                    content_ok=step.get("content_ok"),
                    format_ok=step.get("format_ok"),
                )
                if finish == "length":
                    data["_cutoffs"].append(cand)
                elif step["ok"]:
                    data["_goods"].append(cand)
                else:
                    data["_bads"].append(cand)
            assistant_msg = {"role": "assistant", "content": step.get("answer", "")}
            if step.get("calls"):
                assistant_msg["tool_calls"] = step["calls"]
            prefix.append(assistant_msg)

    def pick_shortest(cands):
        return min(cands, key=lambda c: (c["completion_tokens"] is None, c["completion_tokens"] or 0, c["seed"]))

    def pick_longest(cands):
        return max(cands, key=lambda c: (c["completion_tokens"] is not None, c["completion_tokens"] or 0, -c["seed"]))

    pairs = []
    counts = dict(correctness=0, cutoff=0, length=0)
    for data in buckets.values():
        goods = data.pop("_goods")
        bads = data.pop("_bads")
        cutoffs = data.pop("_cutoffs")
        if not goods:
            continue
        chosen = pick_shortest(goods)
        if bads:
            rej = pick_shortest(bads)
            pairs.append({**data, "pair_type": "correctness", "chosen": chosen, "rejected": rej})
            counts["correctness"] += 1
        elif include_cutoffs and cutoffs:
            rej = pick_longest(cutoffs)
            pairs.append({**data, "pair_type": "cutoff", "chosen": chosen, "rejected": rej})
            counts["cutoff"] += 1
        elif min_length_ratio is not None and len(goods) >= 2:
            longest = pick_longest(goods)
            s_tok, l_tok = chosen["completion_tokens"], longest["completion_tokens"]
            if (
                longest["seed"] != chosen["seed"]
                and s_tok is not None and l_tok is not None and s_tok > 0
                and l_tok >= min_length_ratio * s_tok
            ):
                pairs.append({**data, "pair_type": "length", "chosen": chosen, "rejected": longest})
                counts["length"] += 1
    write(output, pairs)
    return dict(
        verified_pairs=len(pairs),
        correctness_pairs=counts["correctness"],
        cutoff_pairs=counts["cutoff"],
        length_pairs=counts["length"],
        unique_prefixes=len(buckets),
        splits=sorted({c["split"] for c in cases}),
    )


def export_sft(manifest, output):
    """Export programmatically solved, single-turn train examples only."""
    items = load_manifest(manifest)
    if any(c["split"] != "train" or "turns" in c for c in items):
        raise ValueError("reference export requires single-turn training items")

    def render(c):
        user = {"role": "user", "content": c["prompt"]}
        msg = {"role": "assistant"}
        result = dict(id=c["id"], messages=[user, msg])
        if "tools" in c:
            result["tools"] = c["tools"]
            if c["gold"] is None:
                msg["content"] = "HOLD"
            else:
                msg.update(content=None, tool_calls=[dict(id="call_0", type="function", function={
                    "name": c["gold"]["name"], "arguments": dump(c["gold"]["args"])})])
        else:
            msg["content"] = c["gold"] if c["kind"] == "text" else dump(c["gold"])
        return result

    write(output, map(render, items))
    return dict(exported=len(items))


def select(manifest, traces, output, pairs=2, controls=0, target=0.55):
    """Build a balanced development subset from a frozen baseline run. Never split twins."""
    cases = load_manifest(manifest)
    if any(c["split"] != "eval" for c in cases):
        raise ValueError("use evaluation pool only, never tune on holdout")
    runs, config = checked(traces)
    if config["manifest"] != digest(cases):
        raise ValueError("wrong baseline pool")
    if not 0 < target < 1 or not 0 <= controls < pairs:
        raise ValueError("require 0 < target < 1 and 0 <= controls < pairs")
    chosen, stats = [], {}
    for family, pool in groups(cases, lambda c: c["family"]).items():
        twins = groups(pool, lambda c: c["pair"])
        if pairs > len(twins):
            raise ValueError(f"{family} contains only {len(twins)} pairs")
        scored = {}
        for key, twin in twins.items():
            observations = [runs[(c["id"], seed)] for c in twin for seed in config["seeds"]]
            # Do not promote token truncation to a hard reasoning example.
            if any(row["cutoff"] for row in observations):
                continue
            scored[key] = mean(row["step_accuracy"] for row in observations)
        if len(scored) < pairs:
            raise ValueError(f"{family} has too few complete pairs; check token limits")
        keep = sorted(scored, key=lambda k: (-scored[k], k))[:controls]
        keep += sorted(set(scored)-set(keep), key=lambda k: (abs(scored[k]-target), k))[:pairs-controls]
        stats[family] = [round(scored[k], 4) for k in keep]
        chosen.append([twins[k] for k in keep])
    write(output, (c for block in zip(*chosen) for twin in block for c in twin))
    return dict(selected_pairs=len(chosen)*pairs, baseline_pair_means=stats,
                sampling_seeds=config["seeds"], warning="Development set only. Validate on fresh seeds and holdout.")


def matrix(baseline, candidates):
    """Compare single-CV ablations against one shared baseline, including Pareto frontier."""
    if not candidates:
        raise ValueError("at least one candidate required")
    rows = {}
    points = []
    base_label = None
    for path in candidates:
        comparison = compare(baseline, path)
        label = comparison["candidate"]
        base_label = comparison["baseline"]
        if label in rows or label == base_label:
            raise ValueError("matrix needs one distinct label per configuration")
        ov = comparison["overall"]
        rows[label] = {d: {k: result[k] for k in ("n", "delta", "gains", "losses", "step_delta",
                                                  "matched_completed_n", "matched_completed_delta")}
                       for d, result in comparison["domains"].items()}
        rows[label]["overall"] = {k: ov.get(k) for k in
                                  ("n", "delta", "delta_ci95", "regression_rate", "recovery_rate",
                                   "matched_completed_n", "matched_completed_delta",
                                   "overall_score_delta", "token_efficiency_delta", "pareto_status")}
        bm, cm = comparison["baseline_metrics"], comparison["candidate_metrics"]
        if not points:
            points.append((base_label, bm["overall_score"], bm.get("mean_completion_tokens")))
        points.append((label, cm["overall_score"], cm.get("mean_completion_tokens")))
    frontier = []
    for name, score, mtok in points:
        if mtok is None:
            continue
        dominated = any(
            pareto_relation(score, mtok, o_score, o_tok) == "dominates"
            for o_name, o_score, o_tok in points if o_name != name and o_tok is not None
        )
        if not dominated:
            frontier.append(name)
    return dict(baseline=base_label, by_candidate=rows, pareto_frontier=sorted(set(frontier)))
