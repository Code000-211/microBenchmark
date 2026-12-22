"""Polished, self-contained HTML reports (Page 1: Report/Compare, Page 2: Leaderboard).

Zero external CDNs or runtime dependencies — works completely offline, supports
Light/Dark mode toggle, tabular numerals, inline SVG Pareto plots, and lightweight
client-side sorting/filtering.
"""
from html import escape
import json


def _pct(v):
    return "—" if v is None else f"{100.0 * v:.2f}%"


def _pp(v):
    return "—" if v is None else f"{100.0 * v:+.2f} pp"


def _num(v, digits=2):
    return "—" if v is None else f"{float(v):.{digits}f}"


def _delta_cls(v):
    if v is None or abs(v) < 1e-9:
        return "neu"
    return "pos" if v > 0 else "neg"


def _inv_delta_cls(v):
    if v is None or v == 0:
        return "neu"
    return "pos" if v < 0 else "neg"


def _bar(delta, scale=0.5):
    if delta is None:
        return '<span class="muted">—</span>'
    frac = min(1.0, abs(delta) / max(scale, 1e-6)) * 50.0
    cls = _delta_cls(delta)
    style = f"left:50%;width:{frac:.1f}%" if delta >= 0 else f"left:{50.0 - frac:.1f}%;width:{frac:.1f}%"
    return f'<div class="dbar"><div class="dbar-fill {cls}" style="{style}"></div><div class="dbar-zero"></div></div>'


def _progress_bar(value):
    if value is None:
        return '<span class="muted">—</span>'
    pct = max(0.0, min(100.0, 100.0 * value))
    return f'<div class="pbar"><div class="pbar-fill" style="width:{pct:.1f}%"></div></div>'


_CSS = """
:root {
  --bg: #f4f6fb;
  --bg-grad: radial-gradient(900px 420px at 10% -5%, rgba(79,70,229,0.08), transparent 60%),
             radial-gradient(800px 380px at 90% -10%, rgba(16,185,129,0.07), transparent 55%);
  --card: #ffffff;
  --card-2: #f8fafc;
  --fg: #0f172a;
  --muted: #64748b;
  --border: #e2e8f0;
  --nav-bg: rgba(255,255,255,0.82);
  --pos: #059669;
  --pos-bg: #ecfdf5;
  --neg: #e11d48;
  --neg-bg: #fff1f2;
  --neu: #475569;
  --neu-bg: #f1f5f9;
  --accent: #4f46e5;
  --accent-bg: #eef2ff;
  --accent-2: #0ea5e9;
  --gold: #d97706;
  --gold-bg: #fffbeb;
  --track: #e2e8f0;
  --shadow: 0 1px 2px rgba(15,23,42,0.04), 0 8px 24px -12px rgba(15,23,42,0.10);
}
[data-theme="dark"] {
  --bg: #0b0f17;
  --bg-grad: radial-gradient(900px 420px at 10% -5%, rgba(99,102,241,0.16), transparent 60%),
             radial-gradient(800px 380px at 90% -10%, rgba(16,185,129,0.12), transparent 55%);
  --card: #121826;
  --card-2: #171f30;
  --fg: #f1f5f9;
  --muted: #94a3b8;
  --border: #243047;
  --nav-bg: rgba(11,15,23,0.82);
  --pos: #34d399;
  --pos-bg: rgba(16,185,129,0.14);
  --neg: #fb7185;
  --neg-bg: rgba(244,63,94,0.15);
  --neu: #cbd5e1;
  --neu-bg: #1e293b;
  --accent: #818cf8;
  --accent-bg: rgba(99,102,241,0.16);
  --accent-2: #38bdf8;
  --gold: #fbbf24;
  --gold-bg: rgba(245,158,11,0.14);
  --track: #243047;
  --shadow: 0 1px 2px rgba(0,0,0,0.35), 0 10px 28px -14px rgba(0,0,0,0.6);
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  background-color: var(--bg); background-image: var(--bg-grad); background-attachment: fixed;
  color: var(--fg); line-height: 1.5; font-feature-settings: "cv02","cv03","cv04","cv11";
  min-height: 100vh;
}
.topnav {
  position: sticky; top: 0; z-index: 20;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  background: var(--nav-bg); border-bottom: 1px solid var(--border);
}
.topnav-inner {
  max-width: 1200px; margin: 0 auto; padding: 12px 24px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 750; font-size: 0.98rem; letter-spacing: -0.02em; }
.brand-dot {
  width: 10px; height: 10px; border-radius: 999px;
  background: linear-gradient(135deg, var(--accent), #10b981);
  box-shadow: 0 0 0 4px var(--accent-bg);
}
.navlinks { display: flex; align-items: center; gap: 6px; }
.navlink {
  text-decoration: none; color: var(--muted); font-size: 0.88rem; font-weight: 600;
  padding: 6px 12px; border-radius: 8px; transition: background .15s, color .15s;
}
.navlink:hover { background: var(--neu-bg); color: var(--fg); }
.navlink.active { background: var(--accent-bg); color: var(--accent); }
.theme-btn {
  border: 1px solid var(--border); background: var(--card); color: var(--fg);
  border-radius: 8px; padding: 6px 10px; font-size: 0.82rem; font-weight: 600;
  cursor: pointer; transition: border-color .15s;
}
.theme-btn:hover { border-color: var(--accent); }
.wrap { max-width: 1200px; margin: 0 auto; padding: 28px 24px 64px; }
.hero {
  background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  padding: 24px 28px; box-shadow: var(--shadow); margin-bottom: 22px;
  display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; flex-wrap: wrap;
}
h1 { margin: 0 0 8px; font-size: 1.65rem; font-weight: 780; letter-spacing: -0.025em; }
h2 {
  margin: 30px 0 12px; font-size: 1.02rem; font-weight: 720; letter-spacing: -0.01em;
  display: flex; align-items: center; gap: 8px;
}
h2::before {
  content: ""; width: 4px; height: 16px; border-radius: 3px; background: var(--accent);
}
.sub { color: var(--muted); font-size: 0.92rem; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.pill {
  display: inline-flex; align-items: center; gap: 4px; padding: 3px 10px; border-radius: 999px;
  font-size: 0.76rem; font-weight: 650; background: var(--neu-bg); color: var(--neu);
  border: 1px solid transparent; letter-spacing: 0.01em;
}
.pill.pos { background: var(--pos-bg); color: var(--pos); }
.pill.neg { background: var(--neg-bg); color: var(--neg); }
.pill.accent { background: var(--accent-bg); color: var(--accent); }
.pill.gold { background: var(--gold-bg); color: var(--gold); }
.quant-tag {
  display: inline-block; padding: 2px 8px; border-radius: 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.75rem; font-weight: 700;
  background: var(--accent-bg); color: var(--accent); border: 1px solid color-mix(in srgb, var(--accent) 22%, transparent);
}
.cta {
  display: inline-flex; align-items: center; gap: 6px; text-decoration: none;
  padding: 9px 15px; border-radius: 10px; font-size: 0.86rem; font-weight: 650;
  background: var(--accent); color: #ffffff; box-shadow: 0 4px 14px -4px rgba(79,70,229,0.55);
  transition: transform .12s, opacity .12s;
}
.cta:hover { transform: translateY(-1px); opacity: 0.94; }
.grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 14px; margin: 18px 0 24px;
}
.card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 14px; padding: 18px 20px; box-shadow: var(--shadow);
}
.card.highlight { border-color: color-mix(in srgb, var(--accent) 40%, var(--border)); }
.card .label { font-size: 0.73rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700; }
.card .value { font-size: 1.55rem; font-weight: 780; margin-top: 6px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.card .meta { font-size: 0.81rem; color: var(--muted); margin-top: 5px; font-variant-numeric: tabular-nums; }
.value.pos, td.pos, span.pos { color: var(--pos); font-weight: 650; }
.value.neg, td.neg, span.neg { color: var(--neg); font-weight: 650; }
.muted { color: var(--muted); }
.filters {
  display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 12px 14px; margin-bottom: 14px; box-shadow: var(--shadow);
}
.filters input, .filters select {
  background: var(--card-2); color: var(--fg); border: 1px solid var(--border);
  border-radius: 8px; padding: 7px 11px; font-size: 0.86rem; outline: none;
}
.filters input:focus, .filters select:focus { border-color: var(--accent); }
.filters label { font-size: 0.84rem; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; cursor: pointer; font-weight: 600; }
.table-wrap {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 14px; overflow-x: auto; box-shadow: var(--shadow);
}
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; font-variant-numeric: tabular-nums; }
th, td { padding: 11px 14px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
th:first-child, td:first-child, th.left, td.left { text-align: left; }
thead th {
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.055em; font-weight: 700;
  color: var(--muted); background: var(--card-2); position: sticky; top: 0;
}
thead th.sortable { cursor: pointer; user-select: none; }
thead th.sortable:hover { color: var(--accent); }
tbody tr:last-child td { border-bottom: none; }
tbody tr:hover { background: color-mix(in srgb, var(--accent) 5%, transparent); }
.rank-badge {
  display: inline-flex; width: 26px; height: 26px; border-radius: 8px;
  align-items: center; justify-content: center; font-weight: 750; font-size: 0.82rem;
  background: var(--neu-bg); color: var(--muted);
}
.rank-1 { background: var(--gold-bg); color: var(--gold); }
.rank-2 { background: var(--neu-bg); color: var(--fg); }
.rank-3 { background: var(--accent-bg); color: var(--accent); }
.dbar {
  position: relative; width: 116px; height: 10px; border-radius: 999px;
  background: var(--track); display: inline-block; vertical-align: middle;
}
.dbar-zero { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1.5px; background: var(--muted); opacity: 0.65; }
.dbar-fill { position: absolute; top: 0; bottom: 0; border-radius: 999px; }
.dbar-fill.pos { background: linear-gradient(90deg, #10b981, #059669); }
.dbar-fill.neg { background: linear-gradient(90deg, #e11d48, #fb7185); }
.pbar { width: 112px; height: 10px; border-radius: 999px; background: var(--track); display: inline-block; vertical-align: middle; overflow: hidden; }
.pbar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); border-radius: 999px; }
.pareto-svg { width: 100%; max-width: 780px; height: auto; display: block; margin: 0 auto; }
.pareto-svg text { font-family: inherit; }
details {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 14px; padding: 14px 18px; margin-top: 12px; box-shadow: var(--shadow);
}
summary { cursor: pointer; font-weight: 650; font-size: 0.92rem; }
.id-list {
  display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.76rem;
}
.id-chip {
  padding: 3px 8px; border-radius: 6px; background: var(--card-2); border: 1px solid var(--border);
}
.empty { padding: 36px 20px; text-align: center; color: var(--muted); }
footer { margin-top: 40px; color: var(--muted); font-size: 0.8rem; text-align: center; }
footer a { color: var(--accent); text-decoration: none; font-weight: 600; }
@media print {
  .topnav, .filters, .cta { display: none !important; }
  .card, .table-wrap, .hero { box-shadow: none !important; break-inside: avoid; }
}
"""

_THEME_JS = """
(function(){
  const root = document.documentElement;
  const saved = localStorage.getItem('oc-theme');
  const preferDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  root.setAttribute('data-theme', saved || (preferDark ? 'dark' : 'light'));
  const btn = document.getElementById('oc-theme-btn');
  if (!btn) return;
  const sync = () => { btn.textContent = root.getAttribute('data-theme') === 'dark' ? 'Light' : 'Dark'; };
  sync();
  btn.addEventListener('click', () => {
    const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    localStorage.setItem('oc-theme', next);
    sync();
  });
})();
"""

_DOMAIN_FILTER_JS = """
(function(){
  const q = document.getElementById('dom-filter');
  const tbl = document.getElementById('dom-table');
  if (!q || !tbl) return;
  q.addEventListener('input', () => {
    const term = q.value.trim().toLowerCase();
    tbl.querySelectorAll('tbody tr').forEach(tr => {
      tr.style.display = !term || tr.textContent.toLowerCase().includes(term) ? '' : 'none';
    });
  });
})();
"""


def _page(title, body_html, raw_json_obj, *, active="report", report_href="report.html",
          leaderboard_href=None, extra_js=""):
    raw = json.dumps(raw_json_obj, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    lb_link = (
        f'<a class="navlink {"active" if active == "leaderboard" else ""}" href="{escape(leaderboard_href)}">Leaderboard</a>'
        if leaderboard_href else ""
    )
    rep_link = f'<a class="navlink {"active" if active == "report" else ""}" href="{escape(report_href)}">Report</a>'
    nav = (
        '<nav class="topnav"><div class="topnav-inner">'
        '<div class="brand"><span class="brand-dot"></span><span>OpenCAST-Bench</span></div>'
        f'<div class="navlinks">{rep_link}{lb_link}'
        '<button type="button" class="theme-btn" id="oc-theme-btn">Dark</button></div>'
        '</div></nav>'
    )
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>{_CSS}</style>\n</head>\n<body>\n{nav}\n<div class=\"wrap\">\n"
        f"{body_html}\n"
        '<footer>Generated by <strong>OpenCAST-Bench</strong> · self-contained report (raw JSON embedded as <code>#opencast-bench-data</code>)</footer>\n'
        "</div>\n"
        f'<script type="application/json" id="opencast-bench-data">{raw}</script>\n'
        f"<script>{_THEME_JS}{extra_js}</script>\n"
        "</body>\n</html>\n"
    )


def _pareto_svg_compare(base_label, base_score, base_tok, cand_label, cand_score, cand_tok):
    if any(v is None for v in (base_score, base_tok, cand_score, cand_tok)):
        return ""
    w, h, pad = 540, 210, 48
    max_x = max(10.0, float(base_tok), float(cand_tok)) * 1.2
    min_y = max(0.0, min(float(base_score), float(cand_score)) - 10.0)
    max_y = min(100.0, max(float(base_score), float(cand_score)) + 10.0)
    if max_y - min_y < 10.0:
        max_y = min(100.0, min_y + 10.0)

    def sx(t):
        return pad + (float(t) / max_x) * (w - 2 * pad)

    def sy(s):
        return (h - pad) - ((float(s) - min_y) / (max_y - min_y)) * (h - 2 * pad)

    bx, by = sx(base_tok), sy(base_score)
    cx, cy = sx(cand_tok), sy(cand_score)
    grid_lines = "".join(
        f'<line x1="{pad}" y1="{sy(yv):.1f}" x2="{w - pad}" y2="{sy(yv):.1f}" stroke="var(--border)" stroke-dasharray="2 4" stroke-width="1"/>'
        f'<text x="{pad - 8}" y="{sy(yv) + 4:.1f}" font-size="10" text-anchor="end" fill="var(--muted)">{yv:.0f}</text>'
        for yv in (min_y, (min_y + max_y) / 2.0, max_y)
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" class="pareto-svg" role="img" aria-label="Pareto comparison chart">'
        f"{grid_lines}"
        f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="var(--border)" stroke-width="1.5"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h - pad}" stroke="var(--border)" stroke-width="1.5"/>'
        f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="var(--accent)" stroke-dasharray="4 3" stroke-width="1.4" opacity="0.7"/>'
        f'<g><title>{escape(str(base_label))}: score {base_score:.2f}, mean {base_tok:.1f} tok</title>'
        f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="7" fill="var(--neu)" stroke="var(--card)" stroke-width="2"/>'
        f'<text x="{bx + 11:.1f}" y="{by - 6:.1f}" font-size="11" fill="var(--muted)">{escape(str(base_label))} ({base_score:.1f})</text></g>'
        f'<g><title>{escape(str(cand_label))}: score {cand_score:.2f}, mean {cand_tok:.1f} tok</title>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="var(--accent)" stroke="var(--card)" stroke-width="2"/>'
        f'<text x="{cx + 11:.1f}" y="{cy + 14:.1f}" font-size="11" font-weight="700" fill="var(--fg)">{escape(str(cand_label))} ({cand_score:.1f})</text></g>'
        f'<text x="{w / 2:.1f}" y="{h - 12}" font-size="11" text-anchor="middle" fill="var(--muted)">Mean completion tokens (← fewer is better)</text>'
        f'<text x="14" y="{h / 2:.1f}" font-size="11" text-anchor="middle" fill="var(--muted)" transform="rotate(-90 14 {h / 2:.1f})">Gesamt-Score (↑ better)</text>'
        "</svg>"
    )


def render_compare_html(cmp_data, *, leaderboard_href=None):
    """Render a paired `compare()` result as a polished, self-contained HTML report."""
    ai = cmp_data["all_items"]
    mc = cmp_data.get("matched_completed")
    base_lbl = escape(str(cmp_data["baseline"]))
    cand_lbl = escape(str(cmp_data["candidate"]))
    tok_delta = ai.get("token_delta")
    tok_frac = ai.get("token_delta_frac")
    tok_txt = "—" if tok_delta is None else f"{tok_delta:+d}"
    tok_sub = "no usage reported" if tok_frac is None else f"{100.0 * tok_frac:+.2f}% completion tokens"
    cut_delta = ai.get("cutoff_delta", 0)
    ci = ai.get("delta_ci95")
    ci_txt = f"95% CI [{_pp(ci[0])}, {_pp(ci[1])}]" if ci else "sparse (no CI)"
    ps = ai.get("pareto_status")
    ps_cls = "pos" if ps == "dominates" else ("neg" if ps == "dominated" else "neu")
    bm = cmp_data.get("baseline_metrics") or {}
    cm = cmp_data.get("candidate_metrics") or {}
    os_val = ai.get("candidate_overall_score")
    os_del = ai.get("overall_score_delta")
    eff_val = ai.get("candidate_token_efficiency")
    eff_del = ai.get("token_efficiency_delta")
    os_meta = "—" if os_del is None else f"{ai.get('baseline_overall_score', 0):.2f} → {os_val:.2f} ({os_del:+.2f})"
    eff_meta = "—" if eff_del is None else f"{ai.get('baseline_token_efficiency', 0):.2f} → {eff_val:.2f} ({eff_del:+.2f})"
    mc_meta = (
        "no shared finished items"
        if mc is None
        else f"{_pct(mc['baseline'])} → {_pct(mc['candidate'])} · +{mc['gains']}/-{mc['losses']} (n={mc['n']})"
    )

    parts = [
        '<header class="hero"><div>',
        f"<h1>{base_lbl} <span class=\"muted\">vs.</span> {cand_lbl}</h1>",
        f'<div class="sub"><span class="pill">n = {ai["n"]}</span>'
        f'<span class="pill">matched = {0 if mc is None else mc["n"]}</span>'
        f'<span class="pill {_delta_cls(ai["delta"])}">All-Items {_pp(ai["delta"])}</span>'
        f'<span class="pill {_delta_cls(None if mc is None else mc["delta"])}">Matched {_pp(None if mc is None else mc["delta"])}</span>'
        + (f'<span class="pill {ps_cls}">Pareto: {escape(ps.upper())}</span>' if ps else "")
        + "</div></div></header>",
        '<div class="grid">',
        f'<div class="card highlight"><div class="label">Gesamt-Score</div>'
        f'<div class="value {_delta_cls(os_del)}">{"—" if os_val is None else f"{os_val:.2f}"}</div>'
        f'<div class="meta">{os_meta}</div></div>',
        f'<div class="card highlight"><div class="label">Token-Efficiency</div>'
        f'<div class="value {_delta_cls(eff_del)}">{"—" if eff_val is None else f"{eff_val:.2f}"}</div>'
        f'<div class="meta">{eff_meta}</div></div>',
        f'<div class="card"><div class="label">All-Items Δ</div>'
        f'<div class="value {_delta_cls(ai["delta"])}">{_pp(ai["delta"])}</div>'
        f'<div class="meta">{_pct(ai["baseline"])} → {_pct(ai["candidate"])} · +{ai["gains"]}/-{ai["losses"]}</div></div>',
        f'<div class="card"><div class="label">Matched-Completed Δ</div>'
        f'<div class="value {_delta_cls(None if mc is None else mc["delta"])}">{_pp(None if mc is None else mc["delta"])}</div>'
        f'<div class="meta">{mc_meta}</div></div>',
        f'<div class="card"><div class="label">Token Delta</div>'
        f'<div class="value {_inv_delta_cls(tok_delta)}">{escape(tok_txt)}</div>'
        f'<div class="meta">{escape(tok_sub)}</div></div>',
        f'<div class="card"><div class="label">Cutoffs Δ</div>'
        f'<div class="value {_inv_delta_cls(cut_delta)}">{cut_delta:+d}</div>'
        f'<div class="meta">{ci_txt}</div></div>',
        "</div>",
    ]
    psvg = _pareto_svg_compare(
        cmp_data["baseline"], bm.get("overall_score"), bm.get("mean_completion_tokens"),
        cmp_data["candidate"], cm.get("overall_score"), cm.get("mean_completion_tokens"),
    )
    if psvg:
        parts.extend(["<h2>Pareto View (Gesamt-Score vs. Mean Tokens)</h2>", f'<div class="card">{psvg}</div>'])

    def mc_val(key, fmt):
        return "—" if mc is None else fmt(mc.get(key))

    rows = [
        ("Items (n)", str(ai["n"]), "—" if mc is None else str(mc["n"])),
        (cmp_data["baseline"], _pct(ai["baseline"]), mc_val("baseline", _pct)),
        (cmp_data["candidate"], _pct(ai["candidate"]), mc_val("candidate", _pct)),
        ("Delta", _pp(ai["delta"]), mc_val("delta", _pp)),
        ("Gains / Losses", f"+{ai['gains']} / -{ai['losses']}",
         "—" if mc is None else f"+{mc['gains']} / -{mc['losses']}"),
        ("Regression Rate", _pct(ai["regression_rate"]), mc_val("regression_rate", _pct)),
        ("Recovery Rate", _pct(ai["recovery_rate"]), mc_val("recovery_rate", _pct)),
        ("Step Delta", _pp(ai["step_delta"]), mc_val("step_delta", _pp)),
    ]
    if ai.get("baseline_tokens_per_solve") is not None or ai.get("candidate_tokens_per_solve") is not None:
        rows.append(("Tokens / Solve",
                     f"{ai.get('baseline_tokens_per_solve')} → {ai.get('candidate_tokens_per_solve')}",
                     "shared subset"))
    parts.extend([
        "<h2>Overall Comparison (All-Items vs. Matched-Completed)</h2>",
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Metric</th><th>All-Items</th><th>Matched-Completed</th>"
        "</tr></thead><tbody>",
    ])
    for lbl, v1, v2 in rows:
        parts.append(f"<tr><td>{escape(str(lbl))}</td><td>{escape(v1)}</td><td>{escape(v2)}</td></tr>")
    parts.append("</tbody></table></div>")

    cats = cmp_data.get("categories")
    if cats:
        parts.extend([
            "<h2>By Category</h2>",
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Category</th><th>Matched Δ Bar</th><th>All-Items Δ</th><th>Matched-Completed Δ</th>"
            "<th>Cutoffs Δ</th><th>Tokens Δ</th>"
            "</tr></thead><tbody>",
        ])
        for cat, block in sorted(cats.items()):
            cai, cmc = block["all_items"], block["matched_completed"]
            mc_d = None if cmc is None else cmc["delta"]
            mc_txt = "—" if cmc is None else f"{_pp(mc_d)} (n={cmc['n']}, +{cmc['gains']}/-{cmc['losses']})"
            ctok = "—" if "token_delta" not in cai else f"{cai['token_delta']:+d}"
            parts.append(
                f"<tr><td><strong>{escape(str(cat))}</strong></td>"
                f"<td>{_bar(mc_d)}</td>"
                f'<td class="{_delta_cls(cai["delta"])}">{_pp(cai["delta"])} <span class="muted">(n={cai["n"]}, +{cai["gains"]}/-{cai["losses"]})</span></td>'
                f'<td class="{_delta_cls(mc_d)}">{escape(mc_txt)}</td>'
                f'<td class="{_inv_delta_cls(cai["cutoff_delta"])}">{cai["cutoff_delta"]:+d}</td>'
                f'<td class="{_inv_delta_cls(cai.get("token_delta"))}">{escape(ctok)}</td></tr>'
            )
        parts.append("</tbody></table></div>")

    domains = cmp_data.get("domains") or {}
    if domains:
        parts.extend([
            "<h2>By Domain</h2>",
            '<div class="filters"><input type="search" id="dom-filter" placeholder="Filter domains…"></div>',
            '<div class="table-wrap"><table id="dom-table"><thead><tr>'
            "<th>Domain</th><th>n</th><th>All-Items Δ</th><th>Matched Δ</th><th>Gains / Losses</th><th>Regression</th>"
            "</tr></thead><tbody>",
        ])
        for dom, res in sorted(domains.items(), key=lambda kv: (kv[1].get("matched_completed_delta") or 0, kv[0])):
            mcd = res.get("matched_completed_delta")
            mcn = res.get("matched_completed_n", 0)
            parts.append(
                f"<tr><td>{escape(str(dom))}</td><td>{res['n']}</td>"
                f'<td class="{_delta_cls(res["delta"])}">{_pp(res["delta"])}</td>'
                f'<td class="{_delta_cls(mcd)}">{_pp(mcd)} <span class="muted">(n={mcn})</span></td>'
                f"<td>+{res['gains']} / -{res['losses']}</td>"
                f"<td>{_pct(res['regression_rate'])}</td></tr>"
            )
        parts.append("</tbody></table></div>")

    for title, ids in (("Losses (regressions)", ai.get("losses_by_id") or []),
                       ("Gains (recoveries)", ai.get("gains_by_id") or [])):
        if ids:
            chips = "".join(f'<span class="id-chip">{escape(str(x))}</span>' for x in ids)
            parts.append(f'<details><summary>{escape(title)} ({len(ids)})</summary><div class="id-list">{chips}</div></details>')

    return _page(f"OpenCAST-Bench: {cmp_data['baseline']} vs {cmp_data['candidate']}",
                 "\n".join(parts), cmp_data, active="report",
                 leaderboard_href=leaderboard_href, extra_js=_DOMAIN_FILTER_JS)


def render_report_html(rep_data, *, model=None, quantization=None, leaderboard_href=None):
    """Render a single-run `report()` result as a polished, self-contained HTML report."""
    ov = rep_data["overall"]
    cfg = rep_data.get("config") or {}
    label = escape(str(cfg.get("label", "run")))
    model_lbl = escape(str(model or cfg.get("model", "")))
    quant_badge = f'<span class="quant-tag">{escape(str(quantization))}</span>' if quantization else ""
    os_r = _num(ov.get("overall_score"))
    eff_r = _num(ov.get("token_efficiency_score"))
    parts = [
        '<header class="hero"><div>',
        f"<h1>{label}</h1>",
        f'<div class="sub"><span class="pill accent">{model_lbl}</span>{quant_badge}'
        f'<span class="pill">n = {ov["n"]}</span>'
        f'<span class="pill">domain macro = {_pct(ov.get("domain_macro"))}</span></div>',
        "</div></header>",
        '<div class="grid">',
        f'<div class="card highlight"><div class="label">Gesamt-Score</div>'
        f'<div class="value">{os_r}</div>'
        f'<div class="meta">category/domain macro (0–100)</div></div>',
        f'<div class="card highlight"><div class="label">Token-Efficiency</div>'
        f'<div class="value">{eff_r}</div>'
        f'<div class="meta">mean {ov.get("mean_completion_tokens")} tok/item</div></div>',
        f'<div class="card"><div class="label">All-Items Accuracy</div>'
        f'<div class="value">{_pct(ov["accuracy"])}</div>'
        f'<div class="meta">pair accuracy {_pct(ov.get("pair_accuracy"))}</div></div>',
        f'<div class="card"><div class="label">Completed-Only</div>'
        f'<div class="value">{_pct(ov.get("completed_accuracy"))}</div>'
        f'<div class="meta">{ov.get("completed_n", ov["n"])} / {ov["n"]} finished</div></div>',
        f'<div class="card"><div class="label">Format vs. Content</div>'
        f'<div class="value">{_pct(ov.get("content_accuracy"))}</div>'
        f'<div class="meta">strict format {_pct(ov.get("format_accuracy"))}</div></div>',
        f'<div class="card"><div class="label">Tokens / Cutoffs</div>'
        f'<div class="value">{ov.get("completion_tokens") if ov.get("completion_tokens") is not None else "—"}</div>'
        f'<div class="meta">cutoffs = {ov.get("cutoffs", 0)} · mean {ov.get("mean_wall_s")} s</div></div>',
        "</div>",
    ]
    cats = rep_data.get("categories")
    if cats:
        parts.extend([
            "<h2>By Category</h2>",
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Category</th><th>Accuracy</th><th>Bar</th><th>Content</th><th>Format</th><th>Cutoffs</th><th>Tokens</th>"
            "</tr></thead><tbody>",
        ])
        for cat, m in sorted(cats.items()):
            parts.append(
                f"<tr><td><strong>{escape(str(cat))}</strong></td>"
                f"<td>{_pct(m['accuracy'])} <span class=\"muted\">(n={m['n']})</span></td>"
                f"<td>{_progress_bar(m['accuracy'])}</td>"
                f"<td>{_pct(m.get('content_accuracy'))}</td>"
                f"<td>{_pct(m.get('format_accuracy'))}</td>"
                f"<td>{m.get('cutoffs', 0)}</td>"
                f"<td>{m.get('completion_tokens') if m.get('completion_tokens') is not None else '—'}</td></tr>"
            )
        parts.append("</tbody></table></div>")

    domains = rep_data.get("domains") or {}
    if domains:
        parts.extend([
            "<h2>By Domain</h2>",
            '<div class="filters"><input type="search" id="dom-filter" placeholder="Filter domains…"></div>',
            '<div class="table-wrap"><table id="dom-table"><thead><tr>'
            "<th>Domain</th><th>n</th><th>Accuracy</th><th>Bar</th><th>Content</th><th>Cutoffs</th>"
            "</tr></thead><tbody>",
        ])
        for dom, m in sorted(domains.items()):
            parts.append(
                f"<tr><td>{escape(str(dom))}</td><td>{m['n']}</td>"
                f"<td>{_pct(m['accuracy'])}</td>"
                f"<td>{_progress_bar(m['accuracy'])}</td>"
                f"<td>{_pct(m.get('content_accuracy'))}</td>"
                f"<td>{m.get('cutoffs', 0)}</td></tr>"
            )
        parts.append("</tbody></table></div>")

    return _page(f"OpenCAST-Bench Report: {cfg.get('label', 'run')}",
                 "\n".join(parts), rep_data, active="report",
                 leaderboard_href=leaderboard_href, extra_js=_DOMAIN_FILTER_JS)
