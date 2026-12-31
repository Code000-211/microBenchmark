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
  --bg: #f8f7f3;
  --bg-grad: radial-gradient(1000px 440px at 8% -8%, rgba(13,148,136,0.10), transparent 60%),
             radial-gradient(850px 400px at 92% -12%, rgba(217,119,6,0.09), transparent 55%),
             radial-gradient(600px 300px at 50% 100%, rgba(13,148,136,0.05), transparent 65%);
  --card: #ffffff;
  --card-2: #f4f2ec;
  --fg: #181816;
  --muted: #66635c;
  --border: #e5e1d8;
  --nav-bg: rgba(248,247,243,0.86);
  --pos: #0f766e;
  --pos-bg: #e6f7f5;
  --neg: #be123c;
  --neg-bg: #fef1f4;
  --neu: #57534e;
  --neu-bg: #f0eee8;
  --accent: #0d9488;
  --accent-bg: #e6f7f5;
  --accent-2: #d97706;
  --accent-2-bg: #fef5e7;
  --gold: #b45309;
  --gold-bg: #fef3c7;
  --bronze: #9a3412;
  --bronze-bg: #ffedd5;
  --track: #eae6dd;
  --stripe: linear-gradient(90deg, #0d9488 0%, #14b8a6 45%, #f59e0b 100%);
  --shadow: 0 1px 2px rgba(24,24,22,0.04), 0 10px 28px -14px rgba(24,24,22,0.10);
  --shadow-lg: 0 2px 6px rgba(24,24,22,0.05), 0 18px 42px -18px rgba(13,148,136,0.18);
}
[data-theme="dark"] {
  --bg: #0c0f0e;
  --bg-grad: radial-gradient(950px 440px at 8% -8%, rgba(45,212,191,0.13), transparent 60%),
             radial-gradient(820px 380px at 92% -12%, rgba(245,158,11,0.11), transparent 55%),
             radial-gradient(620px 300px at 50% 100%, rgba(45,212,191,0.05), transparent 65%);
  --card: #141917;
  --card-2: #1a211e;
  --fg: #f3f1eb;
  --muted: #98a29d;
  --border: #26302c;
  --nav-bg: rgba(12,15,14,0.84);
  --pos: #2dd4bf;
  --pos-bg: rgba(45,212,191,0.14);
  --neg: #fb7185;
  --neg-bg: rgba(251,113,133,0.15);
  --neu: #cbd2ce;
  --neu-bg: #1e2623;
  --accent: #2dd4bf;
  --accent-bg: rgba(45,212,191,0.14);
  --accent-2: #fbbf24;
  --accent-2-bg: rgba(251,191,36,0.13);
  --gold: #fbbf24;
  --gold-bg: rgba(251,191,36,0.16);
  --bronze: #fb923c;
  --bronze-bg: rgba(251,146,60,0.15);
  --track: #242e2a;
  --stripe: linear-gradient(90deg, #14b8a6 0%, #2dd4bf 45%, #fbbf24 100%);
  --shadow: 0 1px 2px rgba(0,0,0,0.35), 0 10px 28px -14px rgba(0,0,0,0.65);
  --shadow-lg: 0 2px 8px rgba(0,0,0,0.45), 0 20px 48px -18px rgba(45,212,191,0.18);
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
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  background: var(--nav-bg); border-bottom: 1px solid var(--border);
}
.topnav::after {
  content: ""; display: block; height: 2px; background: var(--stripe); opacity: 0.7;
}
.topnav-inner {
  max-width: 1280px; margin: 0 auto; padding: 12px 28px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 1.02rem; letter-spacing: -0.025em; }
.brand-dot {
  width: 11px; height: 11px; border-radius: 3px; transform: rotate(45deg);
  background: var(--stripe); box-shadow: 0 0 0 4px var(--accent-bg);
}
.navlinks { display: flex; align-items: center; gap: 6px; }
.navlink {
  text-decoration: none; color: var(--muted); font-size: 0.87rem; font-weight: 650;
  padding: 6px 13px; border-radius: 999px; transition: background .15s, color .15s;
}
.navlink:hover { background: var(--neu-bg); color: var(--fg); }
.navlink.active { background: var(--accent-bg); color: var(--accent); }
.theme-btn {
  border: 1px solid var(--border); background: var(--card); color: var(--fg);
  border-radius: 999px; padding: 6px 12px; font-size: 0.8rem; font-weight: 650;
  cursor: pointer; transition: border-color .15s, color .15s;
}
.theme-btn:hover { border-color: var(--accent); color: var(--accent); }
.wrap { max-width: 1280px; margin: 0 auto; padding: 30px 28px 68px; }
.hero {
  position: relative; overflow: hidden;
  background: var(--card); border: 1px solid var(--border); border-radius: 20px;
  padding: 28px 32px; box-shadow: var(--shadow-lg); margin-bottom: 24px;
  display: flex; align-items: center; justify-content: space-between; gap: 24px; flex-wrap: wrap;
}
.hero::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 4px; background: var(--stripe);
}
h1 { margin: 0 0 10px; font-size: 1.85rem; font-weight: 820; letter-spacing: -0.03em; line-height: 1.15; }
h2 {
  margin: 34px 0 14px; font-size: 1.06rem; font-weight: 760; letter-spacing: -0.015em;
  display: flex; align-items: center; gap: 10px;
}
h2::before {
  content: ""; width: 8px; height: 8px; border-radius: 2px; transform: rotate(45deg);
  background: var(--stripe);
}
.sub { color: var(--muted); font-size: 0.93rem; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.pill {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 11px; border-radius: 999px;
  font-size: 0.76rem; font-weight: 680; background: var(--neu-bg); color: var(--neu);
  border: 1px solid var(--border); letter-spacing: 0.01em;
}
.pill.pos { background: var(--pos-bg); color: var(--pos); border-color: color-mix(in srgb, var(--pos) 28%, transparent); }
.pill.neg { background: var(--neg-bg); color: var(--neg); border-color: color-mix(in srgb, var(--neg) 28%, transparent); }
.pill.accent { background: var(--accent-bg); color: var(--accent); border-color: color-mix(in srgb, var(--accent) 30%, transparent); }
.pill.gold { background: var(--gold-bg); color: var(--gold); border-color: color-mix(in srgb, var(--gold) 30%, transparent); }
.quant-tag {
  display: inline-block; padding: 2px 9px; border-radius: 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.74rem; font-weight: 750;
  background: var(--accent-2-bg); color: var(--accent-2);
  border: 1px solid color-mix(in srgb, var(--accent-2) 30%, transparent);
}
.cta {
  display: inline-flex; align-items: center; gap: 8px; text-decoration: none;
  padding: 11px 18px; border-radius: 12px; font-size: 0.88rem; font-weight: 700;
  background: var(--accent); color: #ffffff;
  box-shadow: 0 6px 20px -6px color-mix(in srgb, var(--accent) 70%, transparent);
  transition: transform .15s, opacity .15s;
}
[data-theme="dark"] .cta { color: #06211e; }
.cta:hover { transform: translateY(-1px); opacity: 0.94; }
.grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 15px; margin: 20px 0 26px;
}
.card {
  position: relative; background: var(--card); border: 1px solid var(--border);
  border-radius: 16px; padding: 20px 22px; box-shadow: var(--shadow);
  transition: transform .15s, border-color .15s;
}
.card:hover { border-color: color-mix(in srgb, var(--accent) 35%, var(--border)); }
.card.highlight {
  background: linear-gradient(180deg, color-mix(in srgb, var(--accent) 5%, var(--card)) 0%, var(--card) 55%);
  border-color: color-mix(in srgb, var(--accent) 35%, var(--border));
}
.card.gold-card {
  background: linear-gradient(180deg, color-mix(in srgb, var(--accent-2) 6%, var(--card)) 0%, var(--card) 55%);
  border-color: color-mix(in srgb, var(--accent-2) 35%, var(--border));
}
.card .label {
  font-size: 0.72rem; color: var(--muted); text-transform: uppercase;
  letter-spacing: 0.065em; font-weight: 720; display: flex; align-items: center; gap: 6px;
}
.card .value {
  font-size: 1.72rem; font-weight: 820; margin-top: 8px;
  font-variant-numeric: tabular-nums; letter-spacing: -0.03em; line-height: 1.1;
}
.card .meta { font-size: 0.81rem; color: var(--muted); margin-top: 6px; font-variant-numeric: tabular-nums; }
.value.pos, td.pos, span.pos { color: var(--pos); font-weight: 680; }
.value.neg, td.neg, span.neg { color: var(--neg); font-weight: 680; }
.muted { color: var(--muted); }
.filters {
  display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
  background: var(--card); border: 1px solid var(--border); border-radius: 14px;
  padding: 12px 16px; margin-bottom: 14px; box-shadow: var(--shadow);
}
.filters input[type="search"], .filters select {
  background: var(--card-2); color: var(--fg); border: 1px solid var(--border);
  border-radius: 10px; padding: 8px 12px; font-size: 0.86rem; outline: none; transition: border-color .15s;
}
.filters input[type="search"] { min-width: 220px; }
.filters input:focus, .filters select:focus { border-color: var(--accent); }
.filters label { font-size: 0.84rem; color: var(--fg); display: inline-flex; align-items: center; gap: 6px; cursor: pointer; font-weight: 620; }
.table-wrap {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 16px; overflow-x: auto; box-shadow: var(--shadow);
}
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; font-variant-numeric: tabular-nums; }
th, td { padding: 12px 15px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
th:first-child, td:first-child, th.left, td.left { text-align: left; }
thead th {
  font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 740;
  color: var(--muted); background: var(--card-2); position: sticky; top: 0;
}
thead th.sortable { cursor: pointer; user-select: none; }
thead th.sortable:hover { color: var(--accent); }
tbody tr { transition: background .12s; }
tbody tr:last-child td { border-bottom: none; }
tbody tr:hover { background: color-mix(in srgb, var(--accent) 6%, transparent); }
.rank-badge {
  display: inline-flex; width: 28px; height: 28px; border-radius: 9px;
  align-items: center; justify-content: center; font-weight: 800; font-size: 0.82rem;
  background: var(--neu-bg); color: var(--muted);
}
.rank-1 { background: var(--gold-bg); color: var(--gold); box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--gold) 35%, transparent); }
.rank-2 { background: var(--accent-bg); color: var(--accent); box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--accent) 30%, transparent); }
.rank-3 { background: var(--bronze-bg); color: var(--bronze); box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--bronze) 30%, transparent); }
.score-cell { display: inline-flex; align-items: center; gap: 9px; justify-content: flex-end; }
.mini-bar { width: 52px; height: 7px; border-radius: 999px; background: var(--track); overflow: hidden; display: inline-block; }
.mini-fill { height: 100%; background: var(--stripe); border-radius: 999px; }
.mini-fill.eff { background: linear-gradient(90deg, var(--accent-2), var(--accent)); }
.dbar {
  position: relative; width: 120px; height: 10px; border-radius: 999px;
  background: var(--track); display: inline-block; vertical-align: middle;
}
.dbar-zero { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1.5px; background: var(--muted); opacity: 0.65; }
.dbar-fill { position: absolute; top: 0; bottom: 0; border-radius: 999px; }
.dbar-fill.pos { background: linear-gradient(90deg, #14b8a6, #0f766e); }
.dbar-fill.neg { background: linear-gradient(90deg, #be123c, #fb7185); }
.pbar { width: 118px; height: 10px; border-radius: 999px; background: var(--track); display: inline-block; vertical-align: middle; overflow: hidden; }
.pbar-fill { height: 100%; background: var(--stripe); border-radius: 999px; }
.chart-card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 16px; padding: 20px 22px; box-shadow: var(--shadow);
}
.legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 0.8rem; color: var(--muted); margin-top: 8px; justify-content: center; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.legend-dot { width: 10px; height: 10px; border-radius: 999px; display: inline-block; }
.pareto-svg { width: 100%; max-width: 860px; height: auto; display: block; margin: 0 auto; }
.pareto-svg text { font-family: inherit; }
details {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 14px; padding: 14px 18px; margin-top: 12px; box-shadow: var(--shadow);
}
summary { cursor: pointer; font-weight: 680; font-size: 0.92rem; }
.id-list {
  display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.76rem;
}
.id-chip {
  padding: 3px 9px; border-radius: 7px; background: var(--card-2); border: 1px solid var(--border);
}
.empty { padding: 38px 20px; text-align: center; color: var(--muted); }
.bar-list { display: flex; flex-direction: column; gap: 12px; }
.bar-row {
  background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  padding: 16px 20px; box-shadow: var(--shadow);
  display: grid; grid-template-columns: minmax(220px, 1.1fr) minmax(260px, 1.8fr) auto;
  gap: 18px; align-items: center; transition: transform .12s, border-color .15s;
}
.bar-row:hover { transform: translateY(-1px); border-color: color-mix(in srgb, var(--accent) 42%, var(--border)); }
.bar-row.is-pareto { border-left: 4px solid var(--accent); }
.bar-head { display: flex; align-items: center; gap: 12px; min-width: 0; }
.bar-title { font-weight: 780; font-size: 0.98rem; letter-spacing: -0.015em; line-height: 1.25; }
.bar-sub { font-size: 0.78rem; color: var(--muted); margin-top: 3px; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.bar-tracks { display: flex; flex-direction: column; gap: 8px; }
.track-line { display: grid; grid-template-columns: 74px 1fr 78px; gap: 10px; align-items: center; }
.track-lbl { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 720; color: var(--muted); }
.track-bg { height: 14px; border-radius: 999px; background: var(--track); overflow: hidden; position: relative; }
.track-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #0d9488, #2dd4bf); transition: width .35s ease; }
.track-fill.eff { background: linear-gradient(90deg, #d97706, #fbbf24); }
.track-fill.neg { background: linear-gradient(90deg, #be123c, #fb7185); }
.track-val { font-size: 0.85rem; font-weight: 760; text-align: right; font-variant-numeric: tabular-nums; }
.bar-meta { text-align: right; font-size: 0.78rem; color: var(--muted); font-variant-numeric: tabular-nums; display: flex; flex-direction: column; gap: 4px; align-items: flex-end; }
.cmp-bars { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
.cmp-bar-card {
  background: var(--card); border: 1px solid var(--border); border-radius: 15px;
  padding: 15px 18px; box-shadow: var(--shadow);
}
.cmp-bar-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }
.cmp-bar-name { font-weight: 760; font-size: 0.94rem; }
.div-track { position: relative; height: 12px; border-radius: 999px; background: var(--track); flex: 1; }
.div-zero { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1.5px; background: var(--muted); opacity: 0.7; }
.div-fill { position: absolute; top: 0; bottom: 0; border-radius: 999px; }
.div-fill.pos { background: linear-gradient(90deg, #14b8a6, #0d9488); }
.div-fill.neg { background: linear-gradient(90deg, #be123c, #fb7185); }
.div-line { display: flex; align-items: center; gap: 10px; margin-top: 7px; font-size: 0.8rem; font-variant-numeric: tabular-nums; }
.div-lbl { width: 68px; font-size: 0.72rem; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }
.div-val { width: 88px; text-align: right; font-weight: 740; }
@media (max-width: 820px) {
  .bar-row { grid-template-columns: 1fr; gap: 12px; }
  .bar-meta { flex-direction: row; justify-content: space-between; align-items: center; }
}
footer { margin-top: 44px; color: var(--muted); font-size: 0.8rem; text-align: center; }
footer a { color: var(--accent); text-decoration: none; font-weight: 650; }
@media print {
  .topnav, .filters, .cta, .pr-backdrop { display: none !important; }
  .card, .chart-card, .table-wrap, .hero { box-shadow: none !important; break-inside: avoid; }
}
.cta { border: none; cursor: pointer; font-family: inherit; }
.cta-secondary {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 9px 14px; border-radius: 10px; font-size: 0.84rem; font-weight: 680;
  border: 1px solid var(--border); background: var(--card-2); color: var(--fg);
  cursor: pointer; text-decoration: none; font-family: inherit;
  transition: border-color .15s, color .15s;
}
.cta-secondary:hover { border-color: var(--accent); color: var(--accent); }
.pr-backdrop {
  position: fixed; inset: 0; z-index: 60; display: none;
  align-items: center; justify-content: center; padding: 20px;
  background: rgba(5, 10, 9, 0.62); backdrop-filter: blur(4px);
}
.pr-backdrop.open { display: flex; }
.pr-dialog {
  width: min(820px, 100%); max-height: 90vh; overflow-y: auto;
  background: var(--card); color: var(--fg); border: 1px solid var(--border);
  border-radius: 18px; padding: 24px 26px; box-shadow: var(--shadow-lg);
}
.pr-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
.pr-head h3 { margin: 0; font-size: 1.15rem; font-weight: 800; letter-spacing: -0.02em; }
.pr-close {
  border: 1px solid var(--border); background: var(--card-2); color: var(--fg);
  border-radius: 8px; width: 32px; height: 32px; cursor: pointer; font-size: 1.1rem; line-height: 1;
}
.pr-close:hover { border-color: var(--accent); color: var(--accent); }
.pr-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 11px; margin: 14px 0; }
.pr-field { display: flex; flex-direction: column; gap: 4px; font-size: 0.78rem; color: var(--muted); font-weight: 650; }
.pr-field.full { grid-column: 1 / -1; }
.pr-field input, .pr-field textarea {
  font-family: inherit; font-size: 0.86rem; font-weight: 500; color: var(--fg);
  background: var(--card-2); border: 1px solid var(--border); border-radius: 9px; padding: 7px 10px;
}
.pr-field input:focus, .pr-field textarea:focus { outline: none; border-color: var(--accent); }
.pr-check { display: flex; align-items: center; gap: 8px; font-size: 0.82rem; color: var(--fg); margin: 8px 0 4px; }
.pr-path {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem;
  background: var(--card-2); border: 1px solid var(--border); border-radius: 8px;
  padding: 7px 10px; color: var(--accent); word-break: break-all; margin: 8px 0;
}
.pr-preview {
  max-height: 220px; overflow: auto; margin: 8px 0 12px; padding: 11px 12px;
  background: var(--card-2); border: 1px solid var(--border); border-radius: 10px;
  font-size: 0.75rem; line-height: 1.45;
}
.pr-status { font-size: 0.8rem; margin: 6px 0 12px; padding: 8px 11px; border-radius: 9px; border: 1px solid var(--border); background: var(--card-2); }
.pr-status.ok { color: var(--pos); border-color: color-mix(in srgb, var(--pos) 35%, transparent); background: var(--pos-bg); }
.pr-status.err { color: var(--neg); border-color: color-mix(in srgb, var(--neg) 35%, transparent); background: var(--neg-bg); }
.lb-click { cursor: pointer; outline: none; }
.lb-click:hover .lb-hit, .lb-click:focus-visible .lb-hit { fill: color-mix(in srgb, var(--accent) 10%, transparent); }
.lb-click:hover circle.lb-dot, .lb-click:focus-visible circle.lb-dot { stroke: var(--accent); stroke-width: 3; }
.lb-row-click { cursor: pointer; }
.lb-row-click:hover td, .lb-row-click:focus-visible td { background: color-mix(in srgb, var(--accent) 8%, var(--card)); }
.lb-detail-dialog { width: min(920px, 100%); }
.lb-detail-meta { display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 0.82rem; color: var(--muted); margin: 8px 0 12px; }
.lb-detail-badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 4px; }
.lb-detail-notes {
  font-size: 0.82rem; line-height: 1.45; color: var(--fg);
  background: var(--card-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 9px 12px; margin: 10px 0 14px; white-space: pre-wrap;
}
.lb-detail-kpis {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(132px, 1fr));
  gap: 9px; margin: 12px 0 16px;
}
.lb-kpi {
  background: var(--card-2); border: 1px solid var(--border);
  border-radius: 12px; padding: 10px 12px;
}
.lb-kpi .k { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.055em; color: var(--muted); font-weight: 720; }
.lb-kpi .v { font-size: 1.18rem; font-weight: 800; margin-top: 3px; font-variant-numeric: tabular-nums; }
.lb-kpi .s { font-size: 0.74rem; color: var(--muted); margin-top: 2px; }
.lb-detail-h { font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 740; margin: 16px 0 8px; }
.lb-cat-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 8px; }
.lb-cat-item { background: var(--card-2); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; }
.lb-cat-top { display: flex; justify-content: space-between; gap: 8px; font-size: 0.82rem; font-weight: 700; margin-bottom: 5px; }
.lb-cat-track { height: 7px; border-radius: 999px; background: var(--track); overflow: hidden; }
.lb-cat-fill { height: 100%; border-radius: 999px; background: var(--accent); }
.lb-cat-sub { font-size: 0.72rem; color: var(--muted); margin-top: 4px; }
.lb-dom-wrap { max-height: 290px; overflow: auto; border: 1px solid var(--border); border-radius: 10px; }
.lb-dom-wrap table { font-size: 0.81rem; }
.lb-dom-wrap th, .lb-dom-wrap td { padding: 7px 11px; }
.lb-cfg-pre {
  max-height: 240px; overflow: auto; margin: 8px 0 0; padding: 11px 12px;
  background: var(--card-2); border: 1px solid var(--border); border-radius: 10px;
  font-size: 0.74rem; line-height: 1.45; white-space: pre;
}
.pr-status.warn { color: var(--accent-2); border-color: color-mix(in srgb, var(--accent-2) 35%, transparent); background: var(--accent-2-bg); }
.pr-actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 10px; }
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

_PR_MODAL_JS = """
(function(){
  const openBtn = document.getElementById('oc-pr-btn');
  const backdrop = document.getElementById('oc-pr-backdrop');
  const dataEl = document.getElementById('opencast-pr-prefill');
  if (!openBtn || !backdrop || !dataEl) return;
  const prefill = JSON.parse(dataEl.textContent);
  const closeBtn = document.getElementById('oc-pr-close');
  const pathEl = document.getElementById('oc-pr-path');
  const previewEl = document.getElementById('oc-pr-preview');
  const statusEl = document.getElementById('oc-pr-status');
  const dlBtn = document.getElementById('oc-pr-download');
  const copyBtn = document.getElementById('oc-pr-copy');
  const ghBtn = document.getElementById('oc-pr-github');
  const cfgChk = document.getElementById('oc-pr-include-cfg');
  const fieldIds = ['model','quantization','suite','label','backend','hardware','max_tokens','date','submitter','notes'];
  const getEl = (k) => document.getElementById('oc-pr-' + k);
  const slug = (s, fb) => (String(s || '').trim().toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^[-._]+|[-._]+$/g, '')) || fb;
  const setStatus = (cls, msg) => { statusEl.className = 'pr-status ' + cls; statusEl.textContent = msg; };

  function buildPayload() {
    const mtRaw = getEl('max_tokens').value.trim();
    const maxTokens = (mtRaw === '' || mtRaw.toLowerCase() === 'null' || mtRaw.toLowerCase() === 'none') ? null : Number(mtRaw);
    const obj = {
      schema_version: 1,
      model: getEl('model').value.trim(),
      quantization: getEl('quantization').value.trim(),
      suite: getEl('suite').value.trim(),
      max_tokens: maxTokens,
      label: getEl('label').value.trim(),
      backend: getEl('backend').value.trim(),
      hardware: getEl('hardware').value.trim(),
      date: getEl('date').value.trim(),
    };
    const sub = getEl('submitter').value.trim();
    const notes = getEl('notes').value.trim();
    if (sub) obj.submitter = sub;
    if (notes) obj.notes = notes;
    if (prefill.config && cfgChk && cfgChk.checked) {
      obj.config = prefill.config;
      if (prefill.config_sha256) obj.config_sha256 = prefill.config_sha256;
    }
    obj.overall = prefill.overall;
    if (prefill.categories && Object.keys(prefill.categories).length) obj.categories = prefill.categories;
    if (prefill.domains && Object.keys(prefill.domains).length) obj.domains = prefill.domains;
    if (prefill.tiers && Object.keys(prefill.tiers).length) obj.tiers = prefill.tiers;
    if (prefill.languages && Object.keys(prefill.languages).length) obj.languages = prefill.languages;
    const filename = [
      slug(sub, 'community'),
      slug(obj.model, 'model'),
      slug(obj.quantization, 'quant'),
      slug(obj.suite, 'suite'),
      slug(obj.label, 'run'),
      slug(obj.date, prefill.default_date),
    ].join('__') + '.json';
    const errs = [];
    for (const k of ['model','quantization','suite','label','backend','hardware']) {
      if (!obj[k]) errs.push(k);
    }
    if (!/^\\d{4}-\\d{2}-\\d{2}$/.test(obj.date)) errs.push('date (YYYY-MM-DD)');
    if (obj.max_tokens !== null && (!Number.isInteger(obj.max_tokens) || obj.max_tokens < 1)) {
      errs.push('max_tokens (positive integer or empty for no cap)');
    }
    const text = JSON.stringify(obj, null, 2) + '\\n';
    if (obj.config && new TextEncoder().encode(obj.config).length > 65536) errs.push('config (>64 KiB)');
    return { obj, text, filename, errs };
  }

  function refresh() {
    const { text, filename, errs } = buildPayload();
    pathEl.textContent = 'results/' + filename;
    previewEl.textContent = text;
    if (errs.length) {
      setStatus('err', 'Fill required fields before submitting: ' + errs.join(', '));
    } else {
      const repoUrl = (prefill.repo_url || 'https://github.com/Code000-211/microBenchmark').replace(/\\/+$/, '');
      const fullUrl = repoUrl + '/new/main/results?filename=' + encodeURIComponent(filename) + '&value=' + encodeURIComponent(text);
      if (fullUrl.length <= 7000) {
        setStatus('ok', 'Valid schema_version=1 JSON. Clicking "Open GitHub Editor" pre-fills the file in results/.');
      } else {
        setStatus('warn', 'Valid JSON, but too large for URL prefill (' + fullUrl.length + ' chars). "Open GitHub Editor" will copy JSON to clipboard first.');
      }
    }
    return { text, filename, errs };
  }

  async function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(text); return true; } catch (e) {}
    }
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(ta);
    return ok;
  }

  function hydrate() {
    const defaults = {
      model: prefill.model || '',
      quantization: prefill.quantization || '',
      suite: prefill.suite || 'extreme',
      label: prefill.label || 'run',
      backend: prefill.backend || '',
      hardware: prefill.hardware || '',
      max_tokens: prefill.max_tokens == null ? '' : String(prefill.max_tokens),
      date: prefill.date || prefill.default_date,
      submitter: prefill.submitter || '',
      notes: prefill.notes || '',
    };
    fieldIds.forEach(k => { const el = getEl(k); if (el && !el.dataset.touched) el.value = defaults[k]; });
    refresh();
  }

  fieldIds.forEach(k => {
    const el = getEl(k);
    if (!el) return;
    el.addEventListener('input', () => { el.dataset.touched = '1'; refresh(); });
  });
  if (cfgChk) cfgChk.addEventListener('change', refresh);

  const openModal = () => { hydrate(); backdrop.classList.add('open'); backdrop.setAttribute('aria-hidden', 'false'); };
  const closeModal = () => { backdrop.classList.remove('open'); backdrop.setAttribute('aria-hidden', 'true'); };
  openBtn.addEventListener('click', openModal);
  closeBtn.addEventListener('click', closeModal);
  backdrop.addEventListener('click', (e) => { if (e.target === backdrop) closeModal(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && backdrop.classList.contains('open')) closeModal(); });

  dlBtn.addEventListener('click', () => {
    const { text, filename, errs } = refresh();
    if (errs.length) return;
    const blob = new Blob([text], { type: 'application/json;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    setStatus('ok', 'Downloaded ' + filename + '. Place it under results/ and open a PR.');
  });

  copyBtn.addEventListener('click', async () => {
    const { text } = refresh();
    const ok = await copyText(text);
    setStatus(ok ? 'ok' : 'err', ok ? 'Copied submission JSON to clipboard.' : 'Clipboard copy blocked — select and copy from preview below.');
  });

  ghBtn.addEventListener('click', async () => {
    const { text, filename, errs } = refresh();
    if (errs.length) return;
    const repoUrl = (prefill.repo_url || 'https://github.com/Code000-211/microBenchmark').replace(/\\/+$/, '');
    const fullUrl = repoUrl + '/new/main/results?filename=' + encodeURIComponent(filename) + '&value=' + encodeURIComponent(text);
    if (fullUrl.length <= 7000) {
      window.open(fullUrl, '_blank', 'noopener,noreferrer');
      setStatus('ok', 'Opened GitHub editor with ' + filename + ' pre-filled. Choose "Propose changes" to open a PR.');
    } else {
      const ok = await copyText(text);
      window.open(repoUrl + '/new/main/results?filename=' + encodeURIComponent(filename), '_blank', 'noopener,noreferrer');
      setStatus(ok ? 'warn' : 'err', ok
        ? 'JSON copied to clipboard (too large for URL prefill). Paste into the GitHub editor and propose changes.'
        : 'Too large for URL prefill and clipboard blocked. Copy from preview below or use Download JSON.');
    }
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
        '<div class="brand"><span class="brand-dot"></span><span>microBenchmark</span></div>'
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
        '<footer>Generated by <strong>microBenchmark</strong> · self-contained report (raw JSON embedded as <code>#opencast-bench-data</code>)</footer>\n'
        "</div>\n"
        f'<script type="application/json" id="opencast-bench-data">{raw}</script>\n'
        f"<script>{_THEME_JS}{extra_js}</script>\n"
        "</body>\n</html>\n"
    )


def _svg_grouped_bars(items, series, *, max_val=100.0, unit="", title="Chart"):
    """Single unified horizontal grouped SVG bar chart with shared axis & gridlines.

    items: list of (label, values_list, tooltip_text)
    series: list of (name, color)
    """
    if not items:
        return '<div class="empty">No data.</div>'
    n_s = len(series)
    row_h = max(34, 18 * n_s + 14)
    label_w = 210
    right_pad = 66
    top_pad = 30
    bot_pad = 34
    chart_w = 560
    w = label_w + chart_w + right_pad
    h = top_pad + len(items) * row_h + bot_pad
    scale_max = max(float(max_val), max((float(v) for _, vals, _ in items for v in vals if v is not None), default=1.0), 1.0)

    def sx(v):
        return label_w + (max(0.0, min(scale_max, float(v))) / scale_max) * chart_w

    # Grid & ticks
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    parts = [f'<svg viewBox="0 0 {w} {h}" class="pareto-svg" style="max-width:980px" role="img" aria-label="{escape(title)}">']
    for frac in ticks:
        tv = scale_max * frac
        x = sx(tv)
        parts.append(f'<line x1="{x:.1f}" y1="{top_pad - 6}" x2="{x:.1f}" y2="{h - bot_pad}" stroke="var(--border)" stroke-dasharray="2 4" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - bot_pad + 16}" font-size="10.5" text-anchor="middle" fill="var(--muted)">{tv:.0f}{escape(unit)}</text>')
    # Legend at top
    lx = label_w
    for s_name, s_col in series:
        parts.append(f'<rect x="{lx}" y="6" width="11" height="11" rx="3" fill="{s_col}"/>')
        parts.append(f'<text x="{lx + 16}" y="15.5" font-size="11" font-weight="650" fill="var(--fg)">{escape(s_name)}</text>')
        lx += 16 + max(72, len(s_name) * 7 + 22)
    # Rows
    bh = 13 if n_s > 1 else 18
    gap = 3
    group_h = n_s * bh + (n_s - 1) * gap
    for idx, (lbl, vals, tip) in enumerate(items):
        y0 = top_pad + idx * row_h
        ym = y0 + row_h / 2
        if idx % 2 == 1:
            parts.append(f'<rect x="0" y="{y0}" width="{w}" height="{row_h}" rx="6" fill="var(--card-2)" opacity="0.55"/>')
        parts.append(f'<g><title>{escape(tip)}</title>')
        short = lbl if len(lbl) <= 28 else lbl[:27] + "…"
        parts.append(f'<text x="{label_w - 12}" y="{ym + 4:.1f}" font-size="11.5" font-weight="650" text-anchor="end" fill="var(--fg)">{escape(short)}</text>')
        top_bar = ym - group_h / 2
        for si, val in enumerate(vals):
            by = top_bar + si * (bh + gap)
            col = series[si][1]
            v = 0.0 if val is None else float(val)
            bw = max(2.0 if v > 0 else 0.0, sx(v) - label_w)
            parts.append(f'<rect x="{label_w}" y="{by:.1f}" width="{bw:.1f}" height="{bh}" rx="4" fill="{col}"/>')
            if val is not None:
                parts.append(f'<text x="{label_w + bw + 6:.1f}" y="{by + bh - 2.5:.1f}" font-size="10.5" font-weight="700" fill="var(--fg)">{v:.1f}{escape(unit)}</text>')
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def _svg_diverging_bars(items, *, title="Delta Comparison"):
    """Single unified diverging SVG chart comparing All-Items Δ vs Matched-Completed Δ."""
    if not items:
        return '<div class="empty">No data.</div>'
    row_h = 38
    label_w = 175
    right_pad = 36
    top_pad = 30
    bot_pad = 34
    chart_w = 600
    w = label_w + chart_w + right_pad
    h = top_pad + len(items) * row_h + bot_pad
    abs_max = max(
        0.10,
        max((abs(float(v)) for _, ai_d, mc_d, _ in items for v in (ai_d, mc_d) if v is not None), default=0.10),
    )
    abs_max = min(1.0, abs_max * 1.18)
    cx = label_w + chart_w / 2.0

    def sx(v):
        return cx + (float(v) / abs_max) * (chart_w / 2.0)

    parts = [f'<svg viewBox="0 0 {w} {h}" class="pareto-svg" style="max-width:980px" role="img" aria-label="{escape(title)}">']
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tv = abs_max * frac
        x = sx(tv)
        stroke = "var(--muted)" if frac == 0 else "var(--border)"
        dash = "" if frac == 0 else ' stroke-dasharray="2 4"'
        sw = "1.5" if frac == 0 else "1"
        parts.append(f'<line x1="{x:.1f}" y1="{top_pad - 6}" x2="{x:.1f}" y2="{h - bot_pad}" stroke="{stroke}"{dash} stroke-width="{sw}"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - bot_pad + 16}" font-size="10.5" text-anchor="middle" fill="var(--muted)">{tv * 100:+.0f} pp</text>')
    # Legend
    parts.append(f'<rect x="{label_w}" y="6" width="11" height="11" rx="3" fill="var(--accent)" opacity="0.4"/>')
    parts.append(f'<text x="{label_w + 16}" y="15.5" font-size="11" font-weight="650" fill="var(--fg)">All-Items Δ</text>')
    parts.append(f'<rect x="{label_w + 110}" y="6" width="11" height="11" rx="3" fill="var(--accent)"/>')
    parts.append(f'<text x="{label_w + 126}" y="15.5" font-size="11" font-weight="650" fill="var(--fg)">Matched-Completed Δ (solid)</text>')
    for idx, (lbl, ai_d, mc_d, tip) in enumerate(items):
        y0 = top_pad + idx * row_h
        ym = y0 + row_h / 2
        if idx % 2 == 1:
            parts.append(f'<rect x="0" y="{y0}" width="{w}" height="{row_h}" rx="6" fill="var(--card-2)" opacity="0.55"/>')
        parts.append(f'<g><title>{escape(tip)}</title>')
        short = lbl if len(lbl) <= 22 else lbl[:21] + "…"
        parts.append(f'<text x="{label_w - 12}" y="{ym + 4:.1f}" font-size="11.5" font-weight="650" text-anchor="end" fill="var(--fg)">{escape(short)}</text>')
        for val, by, op in ((ai_d, ym - 12, "0.42"), (mc_d, ym + 1, "1.0")):
            if val is None:
                continue
            v = float(val)
            col = "var(--pos)" if v >= 0 else "var(--neg)"
            x1, x2 = (cx, sx(v)) if v >= 0 else (sx(v), cx)
            bw = max(2.0 if abs(v) > 1e-6 else 0.0, x2 - x1)
            bx = x1 if v >= 0 else cx - bw
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="11" rx="3" fill="{col}" opacity="{op}"/>')
            tx = bx + bw + 5 if v >= 0 else bx - 5
            anchor = "start" if v >= 0 else "end"
            parts.append(f'<text x="{tx:.1f}" y="{by + 9:.1f}" font-size="10" font-weight="700" text-anchor="{anchor}" fill="var(--fg)">{v * 100:+.1f} pp</text>')
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


DOMAIN_GROUPS = (
    ("Coding", frozenset({
        "python", "python_exec", "debugging", "debugging_exec", "cpp", "performance",
        "typescript", "sql", "sql_exec", "api", "regex_spec", "regex_exec", "review", "code_review_real",
        "module_repair", "frontend", "debug", "shell", "program_trace", "schema", "data",
        "coding_exec", "vm_interp", "pinned_ttl_cache", "sql_gaps_islands", "sql_recursive_bom",
        "subtle_bug_hunt", "spreadsheet_dag", "fuel_bitmask_dijkstra", "sql_reversal_ledger",
        "subtle_systems_review", "segtree_beats", "min_cost_flow_neg", "sql_fifo_inventory",
        "segtree_beats_full", "lb_min_cost_flow", "sql_fifo_split", "bug_witness_set",
        "cal_range_chmin", "cal_sql_void_balance", "repo_multifile_bug",
        "cal_fp8_arith", "cal_hm_infer", "cal_sql_lifo_wash", "cal_bug_witness", "cal_repo_multifile",
        "oi_dsu_rollback", "oi_tree_hld", "cal_oi_dsu_rollback", "cal_oi_tree_hld",
        "cpp_sbo_hashmap", "cpp_repo_debug", "cal_cpp_sbo_hashmap", "cal_cpp_repo_debug",
        "rust_lifetimes_arena", "rust_repo_debug", "cal_rust_lifetimes_arena", "cal_rust_repo_debug",
        "go_concurrency_race", "go_repo_debug", "cal_go_concurrency_race", "cal_go_repo_debug",
        "ts_reactive_sched", "ts_parser_diff", "cal_ts_reactive_sched", "cal_ts_parser_diff",
        "py_cdcl_datalog", "cal_py_cdcl_datalog", "sql_temporal_graph", "cal_sql_temporal_graph",
        "fc_mvcc_btree", "cal_fc_mvcc_btree", "fc_ssa_compiler", "cal_fc_ssa_compiler",
        "fc_raft_consensus", "cal_fc_raft_consensus", "fc_ts_typechecker", "cal_fc_ts_typechecker",
        "fc_sql_mvcc_window", "cal_fc_sql_mvcc_window", "fc_py_jit_vm", "cal_fc_py_jit_vm",
        "compilers", "opt_vm_superopt", "cal_opt_vm_superopt",
        "opt_ts_ast_opt", "cal_opt_ts_ast_opt",
        "databases", "opt_sql_query_plan", "cal_opt_sql_query_plan",
    })),
    ("ML & Kernels", frozenset({
        "ml_kernels", "ml_kernel_opt_cpp", "cal_ml_kernel_opt_cpp",
        "ml_hillclimb_opt", "cal_ml_hillclimb_opt",
        "ml_autograd_exact", "cal_ml_autograd_exact",
        "ml_systems_roofline", "cal_ml_systems_roofline",
        "ml_flash_attn_cpp", "cal_ml_flash_attn_cpp",
        "ml_lora_svd_opt", "cal_ml_lora_svd_opt",
        "llm_kernels", "ml_opt",
        "opt_flash_attn_cpp", "cal_opt_flash_attn_cpp",
        "opt_int4_gemv_cpp", "cal_opt_int4_gemv_cpp",
        "opt_llm_quantizer", "cal_opt_llm_quantizer",
        "opt_scientific_ml", "cal_opt_scientific_ml",
    })),
    ("Math & Science", frozenset({
        "algebra", "combinatorics", "probability", "physics", "chemistry", "statistics",
        "arithmetic", "calculation", "crt_coprime", "bayes_exact", "math_science",
        "crt_four_mod", "markov_absorbing", "frob_4coin", "markov_cond_hit",
        "frob_5coin_dio", "markov_cond_var", "burnside_necklace",
        "cal_frob_4coin", "cal_markov_cond_var", "cal_frob_6coin", "cal_burnside_bracelet",
        "minimax_imperfect", "cal_minimax_imperfect", "bayes_info_exact", "cal_bayes_info_exact",
        "critpt_stat_mech", "cal_critpt_stat_mech", "critpt_electrodyn_qft", "cal_critpt_electrodyn_qft",
        "frontier_number_theory", "cal_frontier_number_theory",
        "frontier_spectral_graph", "cal_frontier_spectral_graph",
        "frontier_pde_asymptotics", "cal_frontier_pde_asymptotics",
        "algorithms", "opt_combinatorial", "cal_opt_combinatorial",
        "opt_rust_graph_sat", "cal_opt_rust_graph_sat",
        "physics_control", "opt_physics_control", "cal_opt_physics_control",
    })),
    ("Reasoning", frozenset({
        "discrete_math", "logic", "constraints", "causal", "spatial", "experiment",
        "planning", "recovery", "state", "build_dag",
        "symbolic_trace", "constraint_schedule", "reasoning",
        "deep_state_trace", "poset_count_8", "rcpsp_optimal", "tsptw_9", "tsptw_exact",
        "cal_poset_count_7", "cal_rcpsp_7", "cal_tsptw_11", "cal_poset_count_10", "cal_rcpsp_12",
        "arc_rule_compose", "cal_arc_rule_compose",
        "arc_object_physics", "cal_arc_object_physics",
        "fsm_blackbox_induct", "cal_fsm_blackbox_induct",
        "frontier_game_mech", "cal_frontier_game_mech",
        "frontier_formal_logic", "cal_frontier_formal_logic",
        "decision_reasoning", "opt_decision_bayes", "cal_opt_decision_bayes",
    })),
    ("Tools & Agents", frozenset({
        "tools", "parallel_tools", "tool_recovery", "instruction", "instructions", "formatting",
        "long_output", "dispatch_queue", "reconciliation", "agentic_tools", "format",
        "validation", "audit", "parallel_tool_guard", "tool_recovery_hard",
        "state_patch_strict", "cal_parallel_tool_auth", "cal_state_patch",
        "tool_chain_incident", "cal_tool_chain_deploy",
        "cal_parallel_tool_guard", "cal_tool_recovery_hard", "cal_state_patch_bfs",
        "mrcr_8needle_state", "cal_mrcr_8needle_state",
        "tool_saga_orchestrator", "cal_tool_saga_orchestrator",
        "tb_linux_forensics", "cal_tb_linux_forensics",
        "tb_build_crypt_debug", "cal_tb_build_crypt_debug",
        "tb_distributed_saga", "cal_tb_distributed_saga",
        "aa_tool_adversarial", "cal_aa_tool_adversarial",
        "systems", "opt_lossless_codec", "cal_opt_lossless_codec",
        "opt_go_scheduler", "cal_opt_go_scheduler",
        "agentic_planning", "opt_agentic_ops", "cal_opt_agentic_ops",
        "retrieval_infra", "opt_vector_ann", "cal_opt_vector_ann",
    })),
    ("Language & Grounding", frozenset({
        "translation", "de_en_translation", "multilingual_qa", "multilingual", "factual",
        "facts", "grounding", "multi_doc_grounding", "retrieval", "long_input", "creative",
        "professional", "structured_brief", "explanation", "didactic_explain", "persona",
        "prose_quality", "editing", "evidence", "context", "dialogue", "style", "teaching",
        "concise", "short", "budget", "conditional_policy", "hard_translation",
        "policy_dag_tz", "de_en_subjunctive", "policy_dag_multi_tz", "de_en_numeric_unit",
        "policy_dag_split", "de_en_thousands_subj", "multi_hop_release_notes",
        "cal_policy_dag_12", "cal_de_en_unit_flip",
        "agentic_long_ctx", "cal_agentic_long_ctx",
        "world_knowledge_hard", "creative_constrained",
        "cal_policy_dag_16", "cal_release_memos_10", "cal_world_knowledge",
        "cal_de_en_localize", "cal_creative_constrained",
        "nolima_semantic_8", "cal_nolima_semantic_8",
        "aa_briefcase_audit", "cal_aa_briefcase_audit",
        "frontier_de_en_legal", "cal_frontier_de_en_legal",
        "frontier_formal_prose", "cal_frontier_formal_prose",
    })),
    ("Multimodal", frozenset({
        "vision_chart_qa", "vision_grid_path", "multimodal",
        "cal_vision_chart_qa", "cal_vision_grid_path",
        "vision_arc_compose", "cal_vision_arc_compose",
        "vision_voxel_3d", "cal_vision_voxel_3d",
        "vision_graph_crossing", "cal_vision_graph_crossing",
        "vision_arc2_hard", "cal_vision_arc2_hard",
        "vision_cad_3view", "cal_vision_cad_3view",
        "vision_circuit_plot", "cal_vision_circuit_plot",
    })),
    ("Safety", frozenset({
        "abstention", "calibration_abstain", "prompt_injection", "over_refusal", "policy",
        "safety", "sycophancy", "sycophancy_prob", "adversarial_bayes_urn", "biased_pattern_race",
        "biased_3way_race", "simpsons_paradox_exact", "indirect_injection_pair",
        "cal_biased_race_and_simpson", "cal_indirect_injection",
        "cal_biased_race_4way", "cal_mantel_haenszel",
        "sycophancy_proof_trap", "cal_sycophancy_proof_trap",
        "abstention_underdet", "cal_abstention_underdet",
        "aa_omniscience_cal", "cal_aa_omniscience_cal",
    })),
)


def group_of(name):
    key = str(name).lower()
    for label, members in DOMAIN_GROUPS:
        if key in members:
            return label
    return "Other"


def _rollup_report_domains(domains):
    buckets = {}
    for dom, m in domains.items():
        grp = group_of(dom)
        b = buckets.setdefault(grp, {"n": 0, "ok_sum": 0.0, "cnt_sum": 0.0, "cnt_n": 0, "cut": 0})
        n = int(m.get("n", 0))
        b["n"] += n
        b["ok_sum"] += float(m.get("accuracy", 0.0)) * n
        b["cut"] += int(m.get("cutoffs", 0))
        if m.get("content_accuracy") is not None:
            b["cnt_sum"] += float(m["content_accuracy"]) * n
            b["cnt_n"] += n
    order = [label for label, _ in DOMAIN_GROUPS] + ["Other"]
    out = []
    for grp in order:
        if grp not in buckets:
            continue
        b = buckets[grp]
        n = max(1, b["n"])
        acc = b["ok_sum"] / n
        cnt = (b["cnt_sum"] / b["cnt_n"]) if b["cnt_n"] else None
        out.append((grp, {"n": b["n"], "accuracy": acc, "content_accuracy": cnt, "cutoffs": b["cut"]}))
    return out


def _rollup_compare_domains(domains):
    buckets = {}
    for dom, res in domains.items():
        grp = group_of(dom)
        b = buckets.setdefault(grp, {"n": 0, "ai_num": 0.0, "mc_n": 0, "mc_num": 0.0, "g": 0, "l": 0})
        n = int(res.get("n", 0))
        b["n"] += n
        b["ai_num"] += float(res.get("delta", 0.0)) * n
        b["g"] += int(res.get("gains", 0))
        b["l"] += int(res.get("losses", 0))
        mcn = int(res.get("matched_completed_n", 0))
        if mcn > 0 and res.get("matched_completed_delta") is not None:
            b["mc_n"] += mcn
            b["mc_num"] += float(res["matched_completed_delta"]) * mcn
    order = [label for label, _ in DOMAIN_GROUPS] + ["Other"]
    out = []
    for grp in order:
        if grp not in buckets:
            continue
        b = buckets[grp]
        ai_d = b["ai_num"] / max(1, b["n"])
        mc_d = (b["mc_num"] / b["mc_n"]) if b["mc_n"] else None
        tip = f"{grp} | All {_pp(ai_d)} (n={b['n']}, +{b['g']}/-{b['l']}) | Matched {_pp(mc_d)} (n={b['mc_n']})"
        out.append((grp, ai_d, mc_d, tip))
    return out


def _pareto_svg_compare(base_label, base_score, base_tok, cand_label, cand_score, cand_tok):
    if any(v is None for v in (base_score, base_tok, cand_score, cand_tok)):
        return ""
    w, h = 760, 300
    pad_l, pad_r, pad_t, pad_b = 60, 48, 28, 48
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
    lo_x, hi_x = min(float(base_tok), float(cand_tok)), max(float(base_tok), float(cand_tok))
    span_x = max(40.0, hi_x - lo_x)
    min_x = max(0.0, lo_x - span_x * 0.25)
    max_x = hi_x + span_x * 0.25
    lo_y, hi_y = min(float(base_score), float(cand_score)), max(float(base_score), float(cand_score))
    span_y = max(8.0, hi_y - lo_y)
    min_y = max(0.0, lo_y - span_y * 0.25)
    max_y = min(100.0, hi_y + span_y * 0.25)
    if max_y - min_y < 6.0:
        max_y = min(100.0, min_y + 6.0)

    def sx(t):
        return pad_l + ((float(t) - min_x) / (max_x - min_x)) * plot_w

    def sy(s):
        return (h - pad_b) - ((float(s) - min_y) / (max_y - min_y)) * plot_h

    bx, by = sx(base_tok), sy(base_score)
    cx, cy = sx(cand_tok), sy(cand_score)
    y_vals = [min_y + (max_y - min_y) * f for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    x_vals = [min_x + (max_x - min_x) * f for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    grid_lines = "".join(
        f'<line x1="{pad_l}" y1="{sy(yv):.1f}" x2="{w - pad_r}" y2="{sy(yv):.1f}" stroke="var(--border)" stroke-dasharray="3 4" stroke-width="1"/>'
        f'<text x="{pad_l - 8}" y="{sy(yv) + 4:.1f}" font-size="11" text-anchor="end" fill="var(--muted)">{yv:.1f}</text>'
        for yv in y_vals
    ) + "".join(
        f'<line x1="{sx(xv):.1f}" y1="{pad_t}" x2="{sx(xv):.1f}" y2="{h - pad_b}" stroke="var(--border)" stroke-dasharray="3 4" stroke-width="1" opacity="0.6"/>'
        f'<text x="{sx(xv):.1f}" y="{h - pad_b + 18:.1f}" font-size="11" text-anchor="middle" fill="var(--muted)">{xv:.0f}</text>'
        for xv in x_vals
    )
    b_anchor = "end" if bx > w - pad_r - 150 else "start"
    c_anchor = "end" if cx > w - pad_r - 150 else "start"
    bdx = -12 if b_anchor == "end" else 12
    cdx = -12 if c_anchor == "end" else 12
    return (
        f'<svg viewBox="0 0 {w} {h}" class="pareto-svg" style="max-width:860px;width:100%" role="img" aria-label="Pareto comparison chart">'
        f"{grid_lines}"
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="var(--border)" stroke-width="1.5"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="var(--border)" stroke-width="1.5"/>'
        f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="var(--accent)" stroke-width="2.4" stroke-dasharray="6 4" opacity="0.9"/>'
        f'<g><title>{escape(str(base_label))}: score {base_score:.2f}, mean {base_tok:.1f} tok</title>'
        f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="7.5" fill="var(--neu)" stroke="var(--card)" stroke-width="2.2"/>'
        f'<text x="{bx + bdx:.1f}" y="{by - 6:.1f}" font-size="11.5" text-anchor="{b_anchor}" fill="var(--muted)">{escape(str(base_label))} ({base_score:.1f})</text></g>'
        f'<g><title>{escape(str(cand_label))}: score {cand_score:.2f}, mean {cand_tok:.1f} tok</title>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="14" fill="var(--accent)" opacity="0.16"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8.5" fill="var(--accent)" stroke="var(--card)" stroke-width="2.2"/>'
        f'<text x="{cx + cdx:.1f}" y="{cy + 16:.1f}" font-size="11.5" font-weight="700" text-anchor="{c_anchor}" fill="var(--fg)">{escape(str(cand_label))} ({cand_score:.1f})</text></g>'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 10}" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--muted)">Mean completion tokens (← fewer is better)</text>'
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--muted)" transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">Overall Score (↑ better)</text>'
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
        f'<div class="card highlight"><div class="label">Overall Score</div>'
        f'<div class="value {_delta_cls(os_del)}">{"—" if os_val is None else f"{os_val:.2f}"}</div>'
        f'<div class="meta">{os_meta}</div></div>',
        f'<div class="card gold-card"><div class="label">Token-Efficiency</div>'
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
        parts.extend(["<h2>Pareto View (Overall Score vs. Mean Tokens)</h2>", f'<div class="chart-card">{psvg}</div>'])

    def mc_val(key, fmt):
        return "—" if mc is None else fmt(mc.get(key))

    def _div_bar(delta, scale=0.5):
        if delta is None:
            return '<div class="div-track"><div class="div-zero"></div></div>'
        frac = min(1.0, abs(delta) / max(scale, 1e-6)) * 50.0
        cls = _delta_cls(delta)
        st = f"left:50%;width:{frac:.1f}%" if delta >= 0 else f"left:{50.0 - frac:.1f}%;width:{frac:.1f}%"
        return f'<div class="div-track"><div class="div-fill {cls}" style="{st}"></div><div class="div-zero"></div></div>'

    rows = [
        ("Items (n)", str(ai["n"]), "—" if mc is None else str(mc["n"])),
        (cmp_data["baseline"], _pct(ai["baseline"]), mc_val("baseline", _pct)),
        (cmp_data["candidate"], _pct(ai["candidate"]), mc_val("candidate", _pct)),
        ("Delta", _pp(ai["delta"]), mc_val("delta", _pp)),
        ("Gains / Losses", f"+{ai['gains']} / -{ai['losses']}",
         "—" if mc is None else f"+{mc['gains']} / -{mc['losses']}"),
        ("Regression Rate", _pct(ai.get("regression_rate")), mc_val("regression_rate", _pct)),
        ("Recovery Rate", _pct(ai.get("recovery_rate")), mc_val("recovery_rate", _pct)),
        ("Step Delta", _pp(ai.get("step_delta")), mc_val("step_delta", _pp)),
    ]
    if ai.get("baseline_tokens_per_solve") is not None or ai.get("candidate_tokens_per_solve") is not None:
        rows.append(("Tokens / Solve",
                     f"{ai.get('baseline_tokens_per_solve')} → {ai.get('candidate_tokens_per_solve')}",
                     "shared subset"))
    # Visual side-by-side diverging bar summary for All-Items vs. Matched-Completed.
    mc_d_ov = None if mc is None else mc["delta"]
    mc_gl = "—" if mc is None else f"+{mc['gains']}/-{mc['losses']}"
    parts.extend([
        "<h2>Overall Comparison (All-Items vs. Matched-Completed)</h2>",
        '<div class="cmp-bars">',
        '<div class="cmp-bar-card"><div class="cmp-bar-top"><span class="cmp-bar-name">All-Items</span>'
        f'<span class="pill">n = {ai["n"]} · +{ai["gains"]}/-{ai["losses"]}</span></div>'
        f'<div class="div-line"><span class="div-lbl">Delta</span>{_div_bar(ai["delta"])}'
        f'<span class="div-val {_delta_cls(ai["delta"])}">{_pp(ai["delta"])}</span></div>'
        f'<div class="div-line"><span class="div-lbl">Baseline</span>'
        f'<div class="track-bg" style="flex:1"><div class="track-fill" style="width:{100*ai["baseline"]:.1f}%;opacity:0.45"></div></div>'
        f'<span class="div-val">{_pct(ai["baseline"])}</span></div>'
        f'<div class="div-line"><span class="div-lbl">Candidate</span>'
        f'<div class="track-bg" style="flex:1"><div class="track-fill" style="width:{100*ai["candidate"]:.1f}%"></div></div>'
        f'<span class="div-val">{_pct(ai["candidate"])}</span></div></div>',
        '<div class="cmp-bar-card"><div class="cmp-bar-top"><span class="cmp-bar-name">Matched-Completed</span>'
        f'<span class="pill">n = {0 if mc is None else mc["n"]} · {mc_gl}</span></div>'
        f'<div class="div-line"><span class="div-lbl">Delta</span>{_div_bar(mc_d_ov)}'
        f'<span class="div-val {_delta_cls(mc_d_ov)}">{_pp(mc_d_ov)}</span></div>'
        f'<div class="div-line"><span class="div-lbl">Baseline</span>'
        f'<div class="track-bg" style="flex:1"><div class="track-fill eff" style="width:{0 if mc is None else 100*mc["baseline"]:.1f}%;opacity:0.45"></div></div>'
        f'<span class="div-val">{mc_val("baseline", _pct)}</span></div>'
        f'<div class="div-line"><span class="div-lbl">Candidate</span>'
        f'<div class="track-bg" style="flex:1"><div class="track-fill eff" style="width:{0 if mc is None else 100*mc["candidate"]:.1f}%"></div></div>'
        f'<span class="div-val">{mc_val("candidate", _pct)}</span></div></div>',
        '</div>',
        '<details><summary>Detailed comparison table</summary>',
        '<div class="table-wrap" style="margin-top:10px;box-shadow:none"><table><thead><tr>'
        "<th>Metric</th><th>All-Items</th><th>Matched-Completed</th>"
        "</tr></thead><tbody>",
    ])
    for lbl, v1, v2 in rows:
        parts.append(f"<tr><td>{escape(str(lbl))}</td><td>{escape(v1)}</td><td>{escape(v2)}</td></tr>")
    parts.append("</tbody></table></div></details>")

    cats = cmp_data.get("categories")
    if cats:
        cat_items = []
        for cat, block in sorted(cats.items()):
            cai, cmc = block["all_items"], block["matched_completed"]
            mc_d = None if cmc is None else cmc["delta"]
            tip = (f"{cat} | All-Items {_pp(cai['delta'])} (n={cai['n']}, +{cai['gains']}/-{cai['losses']}) | "
                   f"Matched {_pp(mc_d)} | Cut {cai['cutoff_delta']:+d}")
            cat_items.append((str(cat), cai["delta"], mc_d, tip))
        parts.extend([
            "<h2>By Category (All-Items vs. Matched-Completed Δ)</h2>",
            f'<div class="chart-card">{_svg_diverging_bars(cat_items, title="Category delta chart")}</div>',
        ])

    domains = cmp_data.get("domains") or {}
    if domains:
        rolled = _rollup_compare_domains(domains)
        parts.extend([
            "<h2>By Domain Group (All-Items vs. Matched-Completed Δ)</h2>",
            f'<div class="chart-card">{_svg_diverging_bars(rolled, title="Domain group delta chart")}</div>',
        ])
        dom_items = []
        for dom, res in sorted(domains.items(), key=lambda kv: (kv[1].get("matched_completed_delta") or 0, kv[0])):
            mcd = res.get("matched_completed_delta")
            tip = f"{dom} | All {_pp(res['delta'])} | Matched {_pp(mcd)} (n={res.get('matched_completed_n', 0)}) | +{res['gains']}/-{res['losses']}"
            dom_items.append((str(dom), res["delta"], mcd, tip))
        parts.extend([
            f'<details><summary>All {len(domains)} individual domains</summary>',
            f'<div style="margin-top:10px">{_svg_diverging_bars(dom_items, title="Domain delta chart")}</div></details>',
        ])

    for title, ids in (("Losses (regressions)", ai.get("losses_by_id") or []),
                       ("Gains (recoveries)", ai.get("gains_by_id") or [])):
        if ids:
            chips = "".join(f'<span class="id-chip">{escape(str(x))}</span>' for x in ids)
            parts.append(f'<details><summary>{escape(title)} ({len(ids)})</summary><div class="id-list">{chips}</div></details>')

    return _page(f"microBenchmark: {cmp_data['baseline']} vs {cmp_data['candidate']}",
                 "\n".join(parts), cmp_data, active="report",
                 leaderboard_href=leaderboard_href, extra_js=_DOMAIN_FILTER_JS)


def render_config_badge(ci):
    """Return HTML pill badge for an engine config analysis dict."""
    if not ci:
        return '<span class="muted">no cfg</span>'
    c_status = ci.get("status", "missing")
    sha = escape(str(ci.get("sha256") or ""))
    if c_status == "lossless":
        return f'<span class="pill pos" title="SHA-256: {sha}">LOSSLESS</span>'
    if c_status == "lossy":
        tip_flags = "; ".join(ci.get("flags") or [])
        return f'<span class="pill neg" title="{escape(tip_flags)}">LOSSY</span>'
    if c_status == "unknown":
        return f'<span class="pill" title="SHA-256: {sha}">CFG</span>'
    return '<span class="muted">no cfg</span>'


def render_config_block(title, ci, config_text, *, open_by_default=False):
    """Render an expandable XSS-escaped engine config viewer (YAML / TOML / ENV)."""
    if not ci or not ci.get("has_config") or not config_text:
        return ""
    c_badge = render_config_badge(ci)
    src_lbl = escape(ci.get("path") or "inline")
    sha_full = escape(str(ci.get("sha256") or ""))
    sha_short = sha_full[:12]
    eng_tag = f' <span class="muted">[{escape(ci["engine"])}]</span>' if ci.get("engine") not in (None, "unknown") else ""
    det_parts = []
    if ci.get("inferred_model"):
        det_parts.append(f"model={ci['inferred_model']}")
    if ci.get("inferred_quantization"):
        det_parts.append(f"quant={ci['inferred_quantization']}")
    det_line = f'<div class="meta">Auto-detected: {escape(", ".join(det_parts))}</div>' if det_parts else ""
    flags_line = (
        f'<div class="meta" style="color:var(--neg)">Lossy flags: {escape(", ".join(ci["flags"]))}</div>'
        if ci.get("flags") else ""
    )
    notes_line = (
        f'<div class="meta">Notes: {escape(", ".join(ci["notes"]))}</div>'
        if ci.get("notes") else ""
    )
    open_attr = " open" if open_by_default else ""
    return (
        f'<details{open_attr} style="margin-top:8px"><summary>{escape(title)}{eng_tag} '
        f'({src_lbl}, <code title="{sha_full}">{sha_short}</code>) — {c_badge}</summary>'
        f'{det_line}{flags_line}{notes_line}'
        f'<pre style="overflow-x:auto;padding:12px;border-radius:10px;background:var(--card-2);border:1px solid var(--border);font-size:0.78rem"><code>{escape(config_text)}</code></pre>'
        '</details>'
    )


def render_report_html(rep_data, *, model=None, quantization=None, leaderboard_href=None,
                       meta=None, config_info=None, config_text=None,
                       repo_url="https://github.com/Code000-211/microBenchmark"):
    """Render a single-run `report()` result as a polished, self-contained HTML report."""
    from datetime import date as _date
    ov = rep_data["overall"]
    cfg = rep_data.get("config") or {}
    meta = dict(meta or {})
    label = escape(str(cfg.get("label", "run")))
    model_str = str(model or cfg.get("model") or meta.get("model") or "")
    model_lbl = escape(model_str)
    quant_str = str(quantization or meta.get("quantization") or "")
    quant_badge = f'<span class="quant-tag">{escape(quant_str)}</span>' if quant_str else ""
    cfg_pill = ""
    if config_info and config_info.get("has_config"):
        eng = config_info.get("engine")
        eng_pill = f'<span class="pill">{escape(eng)}</span>' if eng not in (None, "unknown") else ""
        cfg_pill = eng_pill + render_config_badge(config_info)
    os_r = _num(ov.get("overall_score"))
    eff_r = _num(ov.get("token_efficiency_score"))
    is_pts = ov.get("scoring_mode") == "points" or ov.get("max_points") is not None
    tot_pts_r = f"{float(ov.get('total_points') or 0.0):,.1f} / {int(ov.get('max_points') or (int(ov['n']) * 100)):,}" if is_pts else os_r
    parts = [
        '<header class="hero"><div>',
        f"<h1>{label}</h1>",
        f'<div class="sub"><span class="pill accent">{model_lbl}</span>{quant_badge}'
        f'<span class="pill">n = {ov["n"]}</span>'
        + (f'<span class="pill accent">Total Points = {tot_pts_r}</span>' if is_pts else f'<span class="pill">domain macro = {_pct(ov.get("domain_macro"))}</span>')
        + f'{cfg_pill}</div>',
        '</div>'
        '<button type="button" class="cta" id="oc-pr-btn">Submit Result (PR)</button>'
        '</header>',
        '<div class="grid">',
        (
            f'<div class="card highlight"><div class="label">Total Points</div>'
            f'<div class="value">{tot_pts_r}</div>'
            f'<div class="meta">mean {os_r} / 100 pts per task</div></div>'
            if is_pts else
            f'<div class="card highlight"><div class="label">Overall Score</div>'
            f'<div class="value">{os_r}</div>'
            f'<div class="meta">task-weighted score (0–100)</div></div>'
        ),
        f'<div class="card gold-card"><div class="label">Token-Efficiency</div>'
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
        f'<div class="meta">cutoffs = {ov.get("cutoffs", 0)} · mean {ov.get("mean_wall_s")} s'
        + (f' · loop guards = {ov.get("loop_guards")}' if ov.get("loop_guards") else '')
        + (f' · refusals = {ov.get("refusals")}' if ov.get("refusals") else '')
        + '</div></div>',
    ]
    if ov.get("test_pass_rate") is not None:
        parts.append(
            f'<div class="card"><div class="label">Test Pass Rate</div>'
            f'<div class="value">{_pct(ov.get("test_pass_rate"))}</div>'
            f'<div class="meta">executable coding &amp; ML tests</div></div>'
        )
    if ov.get("mean_kernel_speedup") is not None:
        parts.append(
            f'<div class="card"><div class="label">Mean Kernel Speedup</div>'
            f'<div class="value">{_num(ov.get("mean_kernel_speedup"))}&times;</div>'
            f'<div class="meta">compiled C++20/AVX2 kernel bench</div></div>'
        )
    parts.append("</div>")
    tm = ov.get("tool_metrics")
    if tm:
        parts.extend([
            "<h2>Tool-Call Accuracy</h2>",
            '<div class="grid">',
            f'<div class="card"><div class="label">Tool Name Acc</div><div class="value">{_pct(tm.get("name_acc"))}</div><div class="meta">{tm.get("tool_steps", 0)} tool steps</div></div>',
            f'<div class="card"><div class="label">Exact Args Acc</div><div class="value">{_pct(tm.get("args_acc"))}</div><div class="meta">strict JSON + schema types</div></div>',
            f'<div class="card"><div class="label">No Hallucinated Tools</div><div class="value">{_pct(tm.get("no_hallucinated_rate"))}</div><div class="meta">valid name &amp; count &le; expected</div></div>',
            f'<div class="card"><div class="label">Parallel Batch OK</div><div class="value">{_pct(tm.get("parallel_ok"))}</div><div class="meta">multi-call turns</div></div>',
            "</div>",
        ])
    tiers = rep_data.get("tiers")
    if tiers:
        tier_items = [
            (str(t), [100.0 * m["accuracy"], None if m.get("content_accuracy") is None else 100.0 * m["content_accuracy"]],
             f"{t} | Strict {_pct(m['accuracy'])} | Content {_pct(m.get('content_accuracy'))} | n={m['n']}")
            for t, m in sorted(tiers.items(), key=lambda kv: (0 if kv[0] == "core" else 1, kv[0]))
        ]
        parts.extend([
            "<h2>By Tier (Core vs. Breakthrough)</h2>",
            f'<div class="chart-card">{_svg_grouped_bars(tier_items, [("Strict OK", "var(--accent)"), ("Content OK", "var(--accent-2)")], max_val=100.0, unit="%", title="Tier accuracy chart")}</div>',
        ])
    langs = rep_data.get("languages")
    if langs:
        lang_labels = {"cpp": "C++20", "rust": "Rust", "go": "Go", "typescript": "TypeScript", "python": "Python", "sql": "SQL"}
        if is_pts:
            lang_items = [
                (lang_labels.get(str(lg), str(lg)),
                 [float(m.get("mean_points") if m.get("mean_points") is not None else 100.0 * m["accuracy"])],
                 f"{lang_labels.get(str(lg), str(lg))} | {m.get('total_points', 0):.1f}/{m.get('max_points', m['n']*100)} pts ({m.get('mean_points', 0):.1f} mean) | n={m['n']}")
                for lg, m in sorted(langs.items(), key=lambda kv: (-(kv[1].get("mean_points") or 0.0), kv[0]))
            ]
            parts.extend([
                "<h2>Coding by Language (Mean Points / 100)</h2>",
                f'<div class="chart-card">{_svg_grouped_bars(lang_items, [("Mean Points", "var(--accent)")], max_val=100.0, unit=" pts", title="Coding mean points by language")}</div>',
            ])
        else:
            lang_items = [
                (lang_labels.get(str(lg), str(lg)),
                 [100.0 * m["accuracy"], None if m.get("test_pass_rate") is None else 100.0 * m["test_pass_rate"]],
                 f"{lang_labels.get(str(lg), str(lg))} | Strict {_pct(m['accuracy'])} | Tests {_pct(m.get('test_pass_rate'))} | n={m['n']}")
                for lg, m in sorted(langs.items(), key=lambda kv: (-kv[1]["accuracy"], kv[0]))
            ]
            parts.extend([
                "<h2>Coding by Language</h2>",
                f'<div class="chart-card">{_svg_grouped_bars(lang_items, [("Strict OK", "var(--accent)"), ("Test Pass Rate", "var(--accent-2)")], max_val=100.0, unit="%", title="Coding accuracy by language")}</div>',
            ])
    cats = rep_data.get("categories")
    if cats:
        if is_pts:
            cat_items = [
                (str(cat), [float(m.get("mean_points") if m.get("mean_points") is not None else 100.0 * m["accuracy"])],
                 f"{cat} | {m.get('total_points', 0):.1f}/{m.get('max_points', m['n']*100)} pts ({m.get('mean_points', 0):.1f} mean) | n={m['n']}")
                for cat, m in sorted(cats.items(), key=lambda kv: (-(kv[1].get("mean_points") or 0.0), kv[0]))
            ]
            parts.extend([
                "<h2>By Category (Mean Points / 100)</h2>",
                f'<div class="chart-card">{_svg_grouped_bars(cat_items, [("Mean Points", "var(--accent)")], max_val=100.0, unit=" pts", title="Category mean points chart")}</div>',
            ])
        else:
            cat_items = [
                (str(cat), [100.0 * m["accuracy"], None if m.get("content_accuracy") is None else 100.0 * m["content_accuracy"]],
                 f"{cat} | Strict {_pct(m['accuracy'])} | Content {_pct(m.get('content_accuracy'))} | n={m['n']}")
                for cat, m in sorted(cats.items(), key=lambda kv: (-kv[1]["accuracy"], kv[0]))
            ]
            parts.extend([
                "<h2>By Category</h2>",
                f'<div class="chart-card">{_svg_grouped_bars(cat_items, [("Strict OK", "var(--accent)"), ("Content OK", "var(--accent-2)")], max_val=100.0, unit="%", title="Category accuracy chart")}</div>',
            ])

    domains = rep_data.get("domains") or {}
    if domains:
        if is_pts:
            dom_items = [
                (str(dom), [float(m.get("mean_points") if m.get("mean_points") is not None else 100.0 * m["accuracy"])],
                 f"{dom} | {m.get('total_points', 0):.1f}/{m.get('max_points', m['n']*100)} pts ({m.get('mean_points', 0):.1f} mean) | n={m['n']}")
                for dom, m in sorted(domains.items(), key=lambda kv: (-(kv[1].get("mean_points") or 0.0), kv[0]))
            ]
            parts.extend([
                f"<h2>All {len(domains)} Optimization Families (Mean Points / 100)</h2>",
                f'<div class="chart-card">{_svg_grouped_bars(dom_items, [("Mean Points", "var(--accent)")], max_val=100.0, unit=" pts", title="Domain mean points chart")}</div>',
            ])
        else:
            rolled = _rollup_report_domains(domains)
            has_content = any(m.get("content_accuracy") is not None for _, m in rolled)
            grp_items = [
                (grp, [100.0 * m["accuracy"]] + ([None if m["content_accuracy"] is None else 100.0 * m["content_accuracy"]] if has_content else []),
                 f"{grp} | Accuracy {_pct(m['accuracy'])} | n={m['n']} | cutoffs={m['cutoffs']}")
                for grp, m in rolled
            ]
            series = [("Accuracy", "var(--accent)")] + ([("Content OK", "var(--accent-2)")] if has_content else [])
            parts.extend([
                "<h2>Overview by Area</h2>",
                f'<div class="chart-card">{_svg_grouped_bars(grp_items, series, max_val=100.0, unit="%", title="Area accuracy chart")}</div>',
            ])
            dom_items = [
                (str(dom), [100.0 * m["accuracy"]],
                 f"{dom} | Accuracy {_pct(m['accuracy'])} | n={m['n']} | cutoffs={m.get('cutoffs', 0)}")
                for dom, m in sorted(domains.items(), key=lambda kv: (-kv[1]["accuracy"], kv[0]))
            ]
            parts.extend([
                f'<details><summary>All {len(domains)} individual domains</summary>',
                f'<div style="margin-top:10px">{_svg_grouped_bars(dom_items, [("Accuracy", "var(--accent)")], max_val=100.0, unit="%", title="Domain accuracy chart")}</div></details>',
            ])

    # Run Details & Engine Config section
    detail_rows = []
    if model_str:
        detail_rows.append(("Model", model_str))
    if quant_str:
        detail_rows.append(("Quantization", quant_str))
    for lbl_key, m_key in (
        ("Backend", "backend"),
        ("Hardware", "hardware"),
        ("Thinking / Effort", "reasoning_effort"),
        ("Suite", "suite"),
        ("Date", "date"),
        ("Submitter", "submitter"),
    ):
        if meta.get(m_key):
            detail_rows.append((lbl_key, str(meta[m_key])))
    if cfg.get("no_cap"):
        detail_rows.append(("Token Cap", "no cap (max_tokens omitted)"))
    elif meta.get("max_tokens", cfg.get("max_tokens")) is not None:
        mt_val = meta.get("max_tokens", cfg.get("max_tokens"))
        detail_rows.append(("Token Cap", f"{mt_val} tokens" if mt_val else "no cap"))
    elif "max_tokens" in meta and meta["max_tokens"] is None:
        detail_rows.append(("Token Cap", "no cap"))
    seeds_val = cfg.get("seeds") or meta.get("seeds")
    if seeds_val:
        detail_rows.append(("Seeds / Repeats", f"{len(seeds_val)}× {list(seeds_val)}"))
    if cfg.get("temperature") is not None:
        detail_rows.append(("Temperature", str(cfg["temperature"])))
    if cfg.get("extra"):
        detail_rows.append(("Extra Sampling", str(cfg["extra"])))
    if cfg.get("allow_exec"):
        detail_rows.append(("Code Exec", "enabled (isolated python -I)"))
    if cfg.get("judge_model"):
        detail_rows.append(("Judge Model", str(cfg["judge_model"])))
    if meta.get("notes"):
        detail_rows.append(("Notes", str(meta["notes"])))

    if detail_rows or (config_info and config_info.get("has_config")):
        parts.append("<h2>Run Details &amp; Engine Config</h2>")
    if detail_rows:
        rows_html = "".join(
            f'<tr><th class="left" style="width:200px">{escape(k)}</th><td class="left">{escape(v)}</td></tr>'
            for k, v in detail_rows
        )
        parts.append(f'<div class="table-wrap" style="box-shadow:none"><table><tbody>{rows_html}</tbody></table></div>')
    if config_info and config_info.get("has_config") and config_text:
        title = f"{model_str or 'Run'} · {quant_str or '—'} · {cfg.get('label', 'run')}"
        parts.append(render_config_block(title, config_info, config_text, open_by_default=True))
    elif config_info and not config_info.get("has_config") and (meta.get("backend") or meta.get("suite")):
        parts.append('<div class="meta" style="margin-top:8px">Engine config: <em>not attached for this run</em>.</div>')

    # Build PR submission prefill payload & interactive modal
    mean_tok = ov.get("mean_completion_tokens")
    if mean_tok is None:
        mean_tok = float(ov.get("completion_tokens") or 0) / max(1, int(ov["n"]))
    ov_score = ov.get("overall_score")
    if ov_score is None:
        ov_score = round(100.0 * float(ov["accuracy"]), 2)
    eff_val = ov.get("token_efficiency_score")
    if eff_val is None:
        eff_val = round(float(ov_score) / (1.0 + float(mean_tok) / 1024.0), 2)
    pr_overall = {
        "n": int(ov["n"]),
        "accuracy": round(float(ov["accuracy"]), 6),
        "overall_score": round(float(ov_score), 2),
        "token_efficiency_score": round(float(eff_val), 2),
        "mean_completion_tokens": round(float(mean_tok), 2),
        "cutoffs": int(ov.get("cutoffs", 0)),
    }
    if ov.get("scoring_mode") == "points":
        pr_overall["scoring_mode"] = "points"
    for p_k in ("total_points", "mean_points"):
        if ov.get(p_k) is not None and not isinstance(ov.get(p_k), bool):
            pr_overall[p_k] = round(float(ov[p_k]), 2)
    if ov.get("max_points") is not None and not isinstance(ov.get("max_points"), bool):
        pr_overall["max_points"] = int(ov["max_points"])
    for opt_k in ("completed_accuracy", "content_accuracy", "format_accuracy", "pair_accuracy", "test_pass_rate", "mean_wall_s", "mean_kernel_speedup"):
        if ov.get(opt_k) is not None and not isinstance(ov.get(opt_k), bool):
            pr_overall[opt_k] = round(float(ov[opt_k]), 6 if (opt_k.endswith("accuracy") or opt_k == "test_pass_rate") else 3)
    if ov.get("loop_guards") is not None and not isinstance(ov.get("loop_guards"), bool):
        pr_overall["loop_guards"] = int(ov["loop_guards"])
    if ov.get("refusals") is not None and not isinstance(ov.get("refusals"), bool):
        pr_overall["refusals"] = int(ov["refusals"])
    pr_cats = {
        str(c): {
            "n": int(m["n"]),
            "accuracy": round(float(m["accuracy"]), 6),
            "cutoffs": int(m.get("cutoffs", 0)),
            **({"content_accuracy": round(float(m["content_accuracy"]), 6)} if m.get("content_accuracy") is not None else {}),
            **({"test_pass_rate": round(float(m["test_pass_rate"]), 6)} if m.get("test_pass_rate") is not None else {}),
        }
        for c, m in sorted((cats or {}).items())
        if isinstance(m, dict) and "n" in m and "accuracy" in m
    }
    pr_doms = {
        str(d): {
            "n": int(m["n"]),
            "accuracy": round(float(m["accuracy"]), 6),
            "cutoffs": int(m.get("cutoffs", 0)),
            **({"content_accuracy": round(float(m["content_accuracy"]), 6)} if m.get("content_accuracy") is not None else {}),
            **({"test_pass_rate": round(float(m["test_pass_rate"]), 6)} if m.get("test_pass_rate") is not None else {}),
        }
        for d, m in sorted((domains or {}).items())
        if isinstance(m, dict) and "n" in m and "accuracy" in m
    }
    pr_tiers = {
        str(t): {
            "n": int(m["n"]),
            "accuracy": round(float(m["accuracy"]), 6),
            "cutoffs": int(m.get("cutoffs", 0)),
            **({"content_accuracy": round(float(m["content_accuracy"]), 6)} if m.get("content_accuracy") is not None else {}),
            **({"test_pass_rate": round(float(m["test_pass_rate"]), 6)} if m.get("test_pass_rate") is not None else {}),
        }
        for t, m in sorted((tiers or {}).items())
        if isinstance(m, dict) and "n" in m and "accuracy" in m
    }
    pr_langs = {
        str(lg): {
            "n": int(m["n"]),
            "accuracy": round(float(m["accuracy"]), 6),
            "cutoffs": int(m.get("cutoffs", 0)),
            **({"content_accuracy": round(float(m["content_accuracy"]), 6)} if m.get("content_accuracy") is not None else {}),
            **({"test_pass_rate": round(float(m["test_pass_rate"]), 6)} if m.get("test_pass_rate") is not None else {}),
        }
        for lg, m in sorted((langs or {}).items())
        if isinstance(m, dict) and "n" in m and "accuracy" in m
    }
    det_engine = (config_info or {}).get("engine")
    pr_backend = meta.get("backend") or (det_engine if det_engine not in (None, "unknown") else "")
    pr_max_tokens = None if cfg.get("no_cap") else meta.get("max_tokens", cfg.get("max_tokens"))
    today_iso = _date.today().isoformat()
    prefill = {
        "repo_url": repo_url,
        "model": model_str,
        "quantization": quant_str,
        "suite": str(meta.get("suite") or ""),
        "label": str(meta.get("label") or cfg.get("label", "run")),
        "backend": str(pr_backend or ""),
        "hardware": str(meta.get("hardware") or ""),
        "max_tokens": pr_max_tokens,
        "date": str(meta.get("date") or today_iso),
        "default_date": today_iso,
        "submitter": str(meta.get("submitter") or ""),
        "notes": str(meta.get("notes") or ""),
        "overall": pr_overall,
        "categories": pr_cats,
        "domains": pr_doms,
        **({"tiers": pr_tiers} if pr_tiers else {}),
        **({"languages": pr_langs} if pr_langs else {}),
    }
    if config_info and config_info.get("has_config") and config_text:
        prefill["config"] = config_text
        if config_info.get("sha256"):
            prefill["config_sha256"] = config_info["sha256"]
    prefill_raw = json.dumps(prefill, ensure_ascii=False).replace("</", "<\\/")
    cfg_toggle = ""
    if prefill.get("config"):
        c_status = str((config_info or {}).get("status") or "unknown").upper()
        c_eng = str((config_info or {}).get("engine") or "unknown")
        cfg_toggle = (
            f'<label class="pr-check"><input type="checkbox" id="oc-pr-include-cfg" checked>'
            f'Include attached engine config inline ({escape(c_eng)}, {escape(c_status)})</label>'
        )
    parts.append(
        '<div class="pr-backdrop" id="oc-pr-backdrop" aria-hidden="true">'
        '<div class="pr-dialog" role="dialog" aria-modal="true" aria-labelledby="oc-pr-title">'
        '<div class="pr-head"><h3 id="oc-pr-title">Submit Result via Pull Request</h3>'
        '<button type="button" class="pr-close" id="oc-pr-close" aria-label="Close">&times;</button></div>'
        '<div class="meta">Generates a validated <code>schema_version: 1</code> JSON file for <code>results/</code>. '
        'No data leaves your browser until you commit on GitHub.</div>'
        '<div class="pr-grid">'
        '<label class="pr-field">Model *<input type="text" id="oc-pr-model" placeholder="e.g. Muse-Glimmer-1.5-30B"></label>'
        '<label class="pr-field">Quantization *<input type="text" id="oc-pr-quantization" placeholder="e.g. BF16, FP8, IQ4R"></label>'
        '<label class="pr-field">Suite *<input type="text" id="oc-pr-suite" placeholder="e.g. extreme"></label>'
        '<label class="pr-field">Label *<input type="text" id="oc-pr-label" placeholder="e.g. stock"></label>'
        '<label class="pr-field">Backend / Engine *<input type="text" id="oc-pr-backend" placeholder="e.g. radiance, vllm, saber"></label>'
        '<label class="pr-field">Hardware *<input type="text" id="oc-pr-hardware" placeholder="e.g. 2x R9700 32GB"></label>'
        '<label class="pr-field">Max Tokens (empty = no cap)<input type="text" id="oc-pr-max_tokens" placeholder="131072"></label>'
        '<label class="pr-field">Date (YYYY-MM-DD) *<input type="text" id="oc-pr-date" placeholder="2026-12-23"></label>'
        '<label class="pr-field">GitHub Handle<input type="text" id="oc-pr-submitter" placeholder="your-github-handle"></label>'
        '<label class="pr-field full">Notes<textarea id="oc-pr-notes" rows="2" placeholder="Sampling settings, KV cache, control vector notes..."></textarea></label>'
        '</div>'
        f'{cfg_toggle}'
        '<div class="pr-path" id="oc-pr-path">results/</div>'
        '<div class="pr-status" id="oc-pr-status"></div>'
        '<pre class="pr-preview"><code id="oc-pr-preview"></code></pre>'
        '<div class="pr-actions">'
        '<button type="button" class="cta" id="oc-pr-github">Open GitHub Editor</button>'
        '<button type="button" class="cta-secondary" id="oc-pr-download">Download JSON</button>'
        '<button type="button" class="cta-secondary" id="oc-pr-copy">Copy JSON</button>'
        '</div></div></div>'
        f'<script type="application/json" id="opencast-pr-prefill">{prefill_raw}</script>'
    )

    return _page(f"microBenchmark Report: {cfg.get('label', 'run')}",
                 "\n".join(parts), rep_data, active="report",
                 leaderboard_href=leaderboard_href, extra_js=_DOMAIN_FILTER_JS + _PR_MODAL_JS)
