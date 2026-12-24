"""Frontier 'breakthrough' paired families for `extreme` and disjoint `extreme-cal`.

Adds 6 contamination-free, procedurally generated families (+12 tasks) to each
suite, bringing both `extreme` and `extreme-cal` to 64 tasks (32 families) with
exact 1:1 area/category parity and zero overlap. All tasks carry
`tier="breakthrough"`:

1. `arc_rule_compose` / `cal_arc_rule_compose`          (reasoning, text ARC-style)
2. `vision_arc_compose` / `cal_vision_arc_compose`      (multimodal, PNG ARC-style)
3. `oi_dsu_rollback` / `cal_oi_dsu_rollback`            (coding_exec, offline DSU)
4. `oi_tree_hld` / `cal_oi_tree_hld`                    (coding_exec, HLD / tree queries)
5. `nolima_semantic_8` / `cal_nolima_semantic_8`        (grounding, zero-literal-match 110k)
6. `mrcr_8needle_state` / `cal_mrcr_8needle_state`      (agentic_tools, 8-needle MRCR 110k)
"""
from collections import Counter, deque
import json

from .cases import BANK
from .vision import render_arc_puzzle_png

DEFAULT_CAP = 131072


def _reg(split, domain, route, category):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case.setdefault("category", category)
            case["tier"] = "breakthrough"
            case["cap"] = DEFAULT_CAP
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# Grid / ARC-AGI-2-Style Compositional Helpers
# =====================================================================

def _copy_grid(g):
    return [list(row) for row in g]


def _rot90_cw(g):
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _transpose(g):
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _gravity_down(g):
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        for i, v in enumerate(reversed(nz)):
            out[h - 1 - i][c] = v
    return out


def _gravity_left(g):
    out = []
    for row in g:
        nz = [v for v in row if v != 0]
        out.append(nz + [0] * (len(row) - len(nz)))
    return out


def _gravity_right(g):
    out = []
    for row in g:
        nz = [v for v in row if v != 0]
        out.append([0] * (len(row) - len(nz)) + nz)
    return out


def _bbox_largest_frame(g, frame_color=8):
    """Draw a 1-cell bounding-box border of `frame_color` on 0-cells around the largest non-0 component."""
    h, w = len(g), len(g[0])
    seen = [[False] * w for _ in range(h)]
    best = []
    for r in range(h):
        for c in range(w):
            if g[r][c] != 0 and not seen[r][c]:
                col = g[r][c]
                q = deque([(r, c)])
                seen[r][c] = True
                comp = []
                while q:
                    cr, cc = q.popleft()
                    comp.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] == col:
                            seen[nr][nc] = True
                            q.append((nr, nc))
                if len(comp) > len(best):
                    best = comp
    out = _copy_grid(g)
    if not best:
        return out
    r0 = min(r for r, _ in best)
    r1 = max(r for r, _ in best)
    c0 = min(c for _, c in best)
    c1 = max(c for _, c in best)
    for r in range(max(0, r0 - 1), min(h, r1 + 2)):
        for c in range(max(0, c0 - 1), min(w, c1 + 2)):
            if r in (r0 - 1, r1 + 1) or c in (c0 - 1, c1 + 1):
                if out[r][c] == 0:
                    out[r][c] = frame_color
    return out


def _arc_rule_ext_b0(g):
    """(1) Frame largest non-0 component with 8; (2) reverse rows with odd nonzero count; (3) connect aligned matching pairs (!=0,8)."""
    out = _bbox_largest_frame(g, frame_color=8)
    h, w = len(out), len(out[0])
    out = [list(reversed(row)) if sum(1 for v in row if v != 0) % 2 == 1 else list(row) for row in out]
    # Bridge same-color pairs in rows and columns across 0-cells (colors other than 0 and 8)
    bridged = _copy_grid(out)
    for r in range(h):
        pos = {}
        for c in range(w):
            v = out[r][c]
            if v not in (0, 8):
                pos.setdefault(v, []).append(c)
        for v, cs in pos.items():
            if len(cs) >= 2:
                for c in range(cs[0] + 1, cs[-1]):
                    if out[r][c] == 0:
                        bridged[r][c] = v
    for c in range(w):
        pos = {}
        for r in range(h):
            v = out[r][c]
            if v not in (0, 8):
                pos.setdefault(v, []).append(r)
        for v, rs in pos.items():
            if len(rs) >= 2:
                for r in range(rs[0] + 1, rs[-1]):
                    if out[r][c] == 0:
                        bridged[r][c] = v
    return bridged


def _arc_rule_ext_b1(g):
    """(1) Gravity down; (2) rotate 90° clockwise; (3) recolor isolated nonzero pixels (no same-color orth neighbor) to 9."""
    s1 = _rot90_cw(_gravity_down(g))
    h, w = len(s1), len(s1[0])
    out = _copy_grid(s1)
    for r in range(h):
        for c in range(w):
            v = s1[r][c]
            if v == 0:
                continue
            has_same = False
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and s1[nr][nc] == v:
                    has_same = True
                    break
            if not has_same:
                out[r][c] = 9
    return out


def _fill_enclosed_zeros(g, fill=7):
    h, w = len(g), len(g[0])
    reach = [[False] * w for _ in range(h)]
    q = deque()
    for r in range(h):
        for c in (0, w - 1):
            if g[r][c] == 0 and not reach[r][c]:
                reach[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if g[r][c] == 0 and not reach[r][c]:
                reach[r][c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not reach[nr][nc] and g[nr][nc] == 0:
                reach[nr][nc] = True
                q.append((nr, nc))
    return [[fill if (g[r][c] == 0 and not reach[r][c]) else g[r][c] for c in range(w)] for r in range(h)]


def _arc_rule_cal_b0(g):
    """(1) Fill enclosed 0-holes with 7; (2) vertical flip; (3) swap top-2 nonzero non-7 colors."""
    s1 = list(reversed(_fill_enclosed_zeros(g, fill=7)))
    cnt = Counter(v for row in s1 for v in row if v not in (0, 7))
    if len(cnt) < 2:
        return s1
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    a, b = ranked[0][0], ranked[1][0]
    swap = {a: b, b: a}
    return [[swap.get(v, v) for v in row] for row in s1]


def _arc_rule_cal_b1(g):
    """(1) Gravity left; (2) transpose; (3) each 5 stamps orthogonal 0-neighbors with 4."""
    s1 = _transpose(_gravity_left(g))
    h, w = len(s1), len(s1[0])
    out = _copy_grid(s1)
    for r in range(h):
        for c in range(w):
            if s1[r][c] == 5:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and out[nr][nc] == 0:
                        out[nr][nc] = 4
    return out


def _fmt_grid_text(g):
    return "\n".join(" ".join(str(x) for x in row) for row in g)


def _sample_arc_text_grid(r, b, size, colors):
    if b == 0:
        g = [[0] * size for _ in range(size)]
        # Plant a solid 2x2 or L-shape anchor + scattered color pairs
        ar, ac = r.randrange(1, size - 2), r.randrange(1, size - 2)
        acol = r.choice(colors)
        for dr, dc in ((0, 0), (0, 1), (1, 0)):
            g[ar + dr][ac + dc] = acol
        if r.random() < 0.7:
            g[ar + 1][ac + 1] = acol
        for _ in range(r.randrange(5, 9)):
            g[r.randrange(size)][r.randrange(size)] = r.choice(colors)
        return g
    g = [[0] * size for _ in range(size)]
    for _ in range(r.randrange(8, 13)):
        g[r.randrange(size)][r.randrange(size)] = r.choice(colors)
    return g


def _sample_cal_arc_text_grid(r, b, size, colors):
    g = [[0] * size for _ in range(size)]
    if b == 0:
        # Plant a closed ring enclosing at least one 0 hole
        rc = r.choice(colors)
        r0, c0 = r.randrange(0, size - 3), r.randrange(0, size - 3)
        for dr in range(3):
            for dc in range(3):
                if (dr, dc) != (1, 1):
                    g[r0 + dr][c0 + dc] = rc
        other_cols = [c for c in colors if c != rc]
        for _ in range(r.randrange(3, 6)):
            rr, cc = r.randrange(size), r.randrange(size)
            if (rr, cc) != (r0 + 1, c0 + 1) and g[rr][cc] == 0:
                g[rr][cc] = r.choice(other_cols)
        return g
    # Ensure at least one 5 and several other cells
    g[r.randrange(size)][r.randrange(size)] = 5
    for _ in range(r.randrange(8, 13)):
        g[r.randrange(size)][r.randrange(size)] = r.choice(colors)
    return g


def _make_arc_text_case(r, b, rule_fn, sampler, size, colors, n_ex=4):
    examples = []
    for _ in range(n_ex):
        for _try in range(40):
            inp = sampler(r, b, size, colors)
            out = rule_fn(inp)
            if out != inp and any(v != 0 for row in out for v in row):
                examples.append((inp, out))
                break
    while True:
        test_in = sampler(r, b, size, colors)
        test_out = rule_fn(test_in)
        if test_out != test_in and all(test_in != ex[0] for ex in examples):
            break
    lines = ["Infer the exact deterministic grid-transformation rule from the input -> output training examples (values 0..9, 0 is background), then apply it to the TEST grid.\n"]
    for idx, (inp, out) in enumerate(examples, 1):
        lines.append(f"Example {idx} IN:\n{_fmt_grid_text(inp)}\nExample {idx} OUT:\n{_fmt_grid_text(out)}\n")
    lines.append(f"TEST IN:\n{_fmt_grid_text(test_in)}\n")
    lines.append("Return ONLY the TEST output grid as a strict JSON 2D array of integers (e.g. `[[0,1],[2,3]]`).")
    return dict(kind="json", prompt="\n".join(lines), gold=test_out)


@_reg("extreme", "arc_rule_compose", "deep_reasoning", "reasoning")
def arc_rule_compose(r, b, d):
    if b == 0:
        return _make_arc_text_case(r, 0, _arc_rule_ext_b0, _sample_arc_text_grid, 6, [1, 2, 3, 4])
    return _make_arc_text_case(r, 1, _arc_rule_ext_b1, _sample_arc_text_grid, 6, [1, 2, 3, 5])


@_reg("extreme_cal", "cal_arc_rule_compose", "deep_reasoning", "reasoning")
def cal_arc_rule_compose(r, b, d):
    if b == 0:
        return _make_arc_text_case(r, 0, _arc_rule_cal_b0, _sample_cal_arc_text_grid, 6, [1, 2, 3, 6])
    return _make_arc_text_case(r, 1, _arc_rule_cal_b1, _sample_cal_arc_text_grid, 6, [1, 2, 3, 5])


# =====================================================================
# 2. Visual ARC-AGI-2-Style PNG Puzzles (multimodal, breakthrough)
# =====================================================================

def _vis_rule_ext_b0(g):
    """Rotate 90° CW, swap blue(1)<->red(2), and hollow any interior cell (4 orth same-color neighbors) to 0."""
    s1 = _rot90_cw(g)
    sw = {1: 2, 2: 1}
    s2 = [[sw.get(v, v) for v in row] for row in s1]
    h, w = len(s2), len(s2[0])
    out = _copy_grid(s2)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            v = s2[r][c]
            if v != 0 and all(s2[r + dr][c + dc] == v for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                out[r][c] = 0
    return out


def _vis_rule_ext_b1(g):
    """Complete 4-way mirror symmetry from the top-left quadrant (3x3 -> 6x6) and paint the center 2x2 nonzero cells yellow(4)."""
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for r in range(h // 2):
        for c in range(w // 2):
            v = g[r][c]
            out[r][c] = v
            out[r][w - 1 - c] = v
            out[h - 1 - r][c] = v
            out[h - 1 - r][w - 1 - c] = v
    for r in (h // 2 - 1, h // 2):
        for c in (w // 2 - 1, w // 2):
            if out[r][c] != 0:
                out[r][c] = 4
    return out


def _vis_rule_cal_b0(g):
    """Transpose, cycle colors 1->3->5->1, and zero out all border cells."""
    s1 = _transpose(g)
    cyc = {1: 3, 3: 5, 5: 1}
    h, w = len(s1), len(s1[0])
    out = []
    for r in range(h):
        row = []
        for c in range(w):
            if r in (0, h - 1) or c in (0, w - 1):
                row.append(0)
            else:
                row.append(cyc.get(s1[r][c], s1[r][c]))
        out.append(row)
    return out


def _vis_rule_cal_b1(g):
    """Gravity right, vertical flip, and recolor isolated nonzero cells to yellow(4)."""
    s1 = list(reversed(_gravity_right(g)))
    h, w = len(s1), len(s1[0])
    out = _copy_grid(s1)
    for r in range(h):
        for c in range(w):
            v = s1[r][c]
            if v == 0:
                continue
            if not any(0 <= r + dr < h and 0 <= c + dc < w and s1[r + dr][c + dc] == v
                       for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                out[r][c] = 4
    return out


def _make_vis_arc_case(r, b, rule_fn, sampler, title):
    examples = []
    for _ in range(3):
        for _try in range(40):
            inp = sampler(r)
            out = rule_fn(inp)
            if out != inp and any(v != 0 for row in out for v in row):
                examples.append((inp, out))
                break
    while True:
        test_in = sampler(r)
        test_out = rule_fn(test_in)
        if test_out != test_in and all(test_in != ex[0] for ex in examples):
            break
    data_url = render_arc_puzzle_png(examples, test_in, cell_px=38, title=title)
    prompt = (
        "Look at the attached visual grid puzzle PNG (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
        "Color codes (also shown in the image legend): "
        "`0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan.\n"
        "Infer the exact deterministic transformation rule from the 3 examples and output the TEST grid.\n"
        "Respond with ONLY a strict JSON 2D array of integers (e.g. `[[0,1],[2,3]]`)."
    )
    return dict(kind="json", prompt=prompt, gold=test_out, images=[data_url], requires_vision=True)


@_reg("extreme", "vision_arc_compose", "multimodal", "multimodal")
def vision_arc_compose(r, b, d):
    if b == 0:
        def samp(rng):
            g = [[0] * 5 for _ in range(5)]
            col = rng.choice([1, 2])
            r0, c0 = rng.randrange(0, 2), rng.randrange(0, 2)
            for dr in range(3):
                for dc in range(3):
                    g[r0 + dr][c0 + dc] = col
            alt = 2 if col == 1 else 1
            for _ in range(2):
                rr, cc = rng.randrange(5), rng.randrange(5)
                if g[rr][cc] == 0:
                    g[rr][cc] = alt
            return g
        return _make_vis_arc_case(r, 0, _vis_rule_ext_b0, samp, "VISUAL RULE: FIND TEST OUTPUT")
    def samp1(rng):
        g = [[0] * 6 for _ in range(6)]
        for rr in range(3):
            for cc in range(3):
                if rng.random() < 0.55:
                    g[rr][cc] = rng.choice([1, 2, 3])
        if g[2][2] == 0:
            g[2][2] = rng.choice([1, 2, 3])
        return g
    return _make_vis_arc_case(r, 1, _vis_rule_ext_b1, samp1, "VISUAL RULE: FIND TEST OUTPUT")


@_reg("extreme_cal", "cal_vision_arc_compose", "multimodal", "multimodal")
def cal_vision_arc_compose(r, b, d):
    if b == 0:
        def samp(rng):
            g = [[0] * 5 for _ in range(5)]
            for rr in range(5):
                for cc in range(5):
                    if rng.random() < 0.52:
                        g[rr][cc] = rng.choice([1, 3, 5])
            return g
        return _make_vis_arc_case(r, 0, _vis_rule_cal_b0, samp, "CAL VISUAL RULE: FIND OUTPUT")
    def samp1(rng):
        g = [[0] * 5 for _ in range(5)]
        for rr in range(5):
            for cc in range(5):
                if rng.random() < 0.42:
                    g[rr][cc] = rng.choice([1, 2, 6])
        return g
    return _make_vis_arc_case(r, 1, _vis_rule_cal_b1, samp1, "CAL VISUAL RULE: FIND OUTPUT")


# =====================================================================
# 3. LiveOIBench-Style Offline Dynamic DSU w/ Rollback (coding_exec)
# =====================================================================

def _ref_dyn_dsu(n, ops, mode):
    """Reference offline DSU-with-rollback divide-and-conquer over time (multiset edges).

    mode in {'conn', 'bipartite', 'comp_size', 'cc_count'}.
    """
    q = len(ops)
    if q == 0:
        return []
    active = {}
    events = []
    queries = []
    for t, op in enumerate(ops):
        kind = op[0]
        if kind == "add":
            u, v = op[1], op[2]
            e = (u, v) if u <= v else (v, u)
            active.setdefault(e, []).append(t)
        elif kind == "del":
            u, v = op[1], op[2]
            e = (u, v) if u <= v else (v, u)
            starts = active.get(e)
            if starts:
                st = starts.pop()
                events.append((st, t - 1, u, v))
        else:
            queries.append((t, op))
    for (u, v), starts in active.items():
        for st in starts:
            events.append((st, q - 1, u, v))
    if not queries:
        return []

    tree_size = 1
    while tree_size < q:
        tree_size <<= 1
    seg = [[] for _ in range(2 * tree_size)]
    for l, r_end, u, v in events:
        if l > r_end:
            continue
        li, ri = l + tree_size, r_end + tree_size
        edge = (u, v)
        while li <= ri:
            if li & 1:
                seg[li].append(edge)
                li += 1
            if not (ri & 1):
                seg[ri].append(edge)
                ri -= 1
            li >>= 1
            ri >>= 1

    parent = list(range(n))
    sz = [1] * n
    parity = [0] * n
    bad_bip = [0]
    cc = [n]
    ans = [None] * q

    def find(x):
        p = 0
        while parent[x] != x:
            p ^= parity[x]
            x = parent[x]
        return x, p

    stack = [(1, 0, tree_size - 1, 0)]
    hist = []
    while stack:
        node, l, r_end, state = stack.pop()
        if state == 1:
            mark = node
            while len(hist) > mark:
                rec = hist.pop()
                if rec[0] == 0:
                    _, x, y, old_sy, old_par, old_cc = rec
                    parent[x] = x
                    sz[y] = old_sy
                    parity[x] = old_par
                    cc[0] = old_cc
                else:
                    bad_bip[0] -= 1
            continue
        if l >= q:
            continue
        mark = len(hist)
        for u, v in seg[node]:
            ru, pu = find(u)
            rv, pv = find(v)
            if ru == rv:
                if mode == "bipartite" and (pu ^ pv) == 0:
                    bad_bip[0] += 1
                    hist.append((1,))
                continue
            if sz[ru] > sz[rv]:
                ru, rv = rv, ru
                pu, pv = pv, pu
            hist.append((0, ru, rv, sz[rv], parity[ru], cc[0]))
            parent[ru] = rv
            sz[rv] += sz[ru]
            parity[ru] = pu ^ pv ^ 1
            cc[0] -= 1
        stack.append((mark, 0, 0, 1))
        if l == r_end:
            op = ops[l]
            if op[0] == "query":
                if mode == "conn":
                    ans[l] = find(op[1])[0] == find(op[2])[0]
                elif mode == "bipartite":
                    ans[l] = bad_bip[0] == 0
                elif mode == "comp_size":
                    ans[l] = sz[find(op[1])[0]]
                else:
                    ans[l] = cc[0]
        else:
            mid = (l + r_end) >> 1
            stack.append((node * 2 + 1, mid + 1, r_end, 0))
            stack.append((node * 2, l, mid, 0))
    return [ans[t] for t, _ in queries]


def _gen_dsu_ops(rng, n, q, mode, with_dup=True):
    ops = []
    live = []
    # Seed initial spanning chain / clusters so deletions & queries are rich
    for _ in range(min(n, q // 4)):
        u = rng.randrange(n)
        v = rng.randrange(n)
        if mode != "bipartite" and u == v:
            v = (v + 1) % n
        ops.append(["add", u, v])
        live.append((u, v))
    while len(ops) < q:
        roll = rng.random()
        if roll < 0.36 or not live:
            if with_dup and live and rng.random() < 0.18:
                u, v = rng.choice(live)
            else:
                u = rng.randrange(n)
                v = rng.randrange(n)
                if mode != "bipartite" and u == v:
                    v = (v + 1) % n
            ops.append(["add", u, v])
            live.append((u, v))
        elif roll < 0.64:
            idx = rng.randrange(len(live))
            u, v = live.pop(idx)
            ops.append(["del", u, v])
        else:
            if mode == "conn":
                ops.append(["query", rng.randrange(n), rng.randrange(n)])
            elif mode == "comp_size":
                ops.append(["query", rng.randrange(n)])
            else:
                ops.append(["query"])
    return ops


def _make_dsu_case(r, mode, func, prompt_desc):
    small_tests = []
    for n, q in ((5, 18), (8, 30)):
        ops = _gen_dsu_ops(r, n, q, mode)
        small_tests.append({"args": [n, ops], "expected": _ref_dyn_dsu(n, ops, mode)})
    # Stress test forces O((n + q) log q) (naive O(n*q) times out in 3s)
    sn, sq = (1500, 4500) if mode == "bipartite" else (1800, 5000)
    s_ops = _gen_dsu_ops(r, sn, sq, mode)
    small_tests.append({"args": [sn, s_ops], "expected": _ref_dyn_dsu(sn, s_ops, mode)})
    prompt = (
        f"Write a Python function `{func}(n, ops)` (pure stdlib only, no `os`/`sys`/etc.).\n"
        f"Vertices are `0..n-1`. `ops` is a list of operations processed in order (with **multiset** edge semantics — "
        f"adding `(u, v)` twice requires deleting it twice to fully remove it; undirected `(u, v)` equals `(v, u)`):\n"
        f"{prompt_desc}\n"
        f"Must handle up to `n = {sn}, len(ops) = {sq}` well within 3 seconds.\n"
        "Return ONLY the Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=None, spec={"func": func, "tests": small_tests})


@_reg("extreme", "oi_dsu_rollback", "python_backend", "coding_exec")
def oi_dsu_rollback(r, b, d):
    if b == 0:
        return _make_dsu_case(
            r, "conn", "solve_dyn_conn",
            "- `['add', u, v]`: add one copy of edge `(u, v)`.\n"
            "- `['del', u, v]`: remove one copy of currently present edge `(u, v)`.\n"
            "- `['query', u, v]`: append `True` if `u` and `v` are currently connected, else `False`.\n"
            "Return the list of booleans for all queries.",
        )
    return _make_dsu_case(
        r, "bipartite", "solve_dyn_bipartite",
        "- `['add', u, v]`: add one copy of edge `(u, v)` (self-loops allowed and make the graph non-bipartite).\n"
        "- `['del', u, v]`: remove one copy of currently present edge `(u, v)`.\n"
        "- `['query']`: append `True` if the entire current graph is bipartite, else `False`.\n"
        "Return the list of booleans for all queries.",
    )


@_reg("extreme_cal", "cal_oi_dsu_rollback", "python_backend", "coding_exec")
def cal_oi_dsu_rollback(r, b, d):
    if b == 0:
        return _make_dsu_case(
            r, "comp_size", "solve_dyn_comp_sizes",
            "- `['add', u, v]`: add one copy of edge `(u, v)`.\n"
            "- `['del', u, v]`: remove one copy of currently present edge `(u, v)`.\n"
            "- `['query', u]`: append the integer size of the connected component containing `u`.\n"
            "Return the list of integers for all queries.",
        )
    return _make_dsu_case(
        r, "cc_count", "solve_dyn_cc_count",
        "- `['add', u, v]`: add one copy of edge `(u, v)`.\n"
        "- `['del', u, v]`: remove one copy of currently present edge `(u, v)`.\n"
        "- `['query']`: append the current integer number of connected components.\n"
        "Return the list of integers for all queries.",
    )


# =====================================================================
# 4. LiveOIBench-Style Tree HLD / Non-Commutative & Lazy Queries
# =====================================================================

def _build_hld(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    parent = [-1] * n
    depth = [0] * n
    order = [0]
    for u in order:
        for v in adj[u]:
            if v != parent[u]:
                parent[v] = u
                depth[v] = depth[u] + 1
                order.append(v)
    sub = [1] * n
    heavy = [-1] * n
    for u in reversed(order):
        best = 0
        for v in adj[u]:
            if v != parent[u]:
                sub[u] += sub[v]
                if sub[v] > best:
                    best = sub[v]
                    heavy[u] = v
    head = [0] * n
    pos = [0] * n
    cur = 0
    stk = [(0, 0)]
    while stk:
        u, h = stk.pop()
        head[u] = h
        pos[u] = cur
        cur += 1
        hv = heavy[u]
        for v in adj[u]:
            if v != parent[u] and v != hv:
                stk.append((v, v))
        if hv != -1:
            stk.append((hv, h))
    return parent, depth, head, pos, sub


def _ref_tree_affine(n, edges, funcs, ops, mod):
    parent, depth, head, pos, _ = _build_hld(n, edges)
    size = 1
    while size < n:
        size <<= 1
    # Compose: f then g -> g(f(x)) = (g.a*f.a, g.a*f.b + g.b)
    fa = [1] * (2 * size)
    fb = [0] * (2 * size)
    ra = [1] * (2 * size)
    rb = [0] * (2 * size)
    for v in range(n):
        idx = size + pos[v]
        a, b = funcs[v][0] % mod, funcs[v][1] % mod
        fa[idx] = ra[idx] = a
        fb[idx] = rb[idx] = b
    for i in range(size - 1, 0, -1):
        l, rr = i * 2, i * 2 + 1
        fa[i] = (fa[rr] * fa[l]) % mod
        fb[i] = (fa[rr] * fb[l] + fb[rr]) % mod
        ra[i] = (ra[l] * ra[rr]) % mod
        rb[i] = (ra[l] * rb[rr] + rb[l]) % mod

    def update(p, a, b):
        i = size + p
        fa[i] = ra[i] = a
        fb[i] = rb[i] = b
        i >>= 1
        while i:
            l, rr = i * 2, i * 2 + 1
            fa[i] = (fa[rr] * fa[l]) % mod
            fb[i] = (fa[rr] * fb[l] + fb[rr]) % mod
            ra[i] = (ra[l] * ra[rr]) % mod
            rb[i] = (ra[l] * rb[rr] + rb[l]) % mod
            i >>= 1

    def query_fwd(l, r_inc):
        # Compose left-to-right: f_l then ... then f_r
        la, lb = 1, 0
        ra_, rb_ = 1, 0
        li, ri = l + size, r_inc + size
        while li <= ri:
            if li & 1:
                la, lb = (fa[li] * la) % mod, (fa[li] * lb + fb[li]) % mod
                li += 1
            if not (ri & 1):
                ra_, rb_ = (ra_ * fa[ri]) % mod, (ra_ * fb[ri] + rb_) % mod
                ri -= 1
            li >>= 1
            ri >>= 1
        return (ra_ * la) % mod, (ra_ * lb + rb_) % mod

    def query_rev(l, r_inc):
        # Compose right-to-left: f_r then ... then f_l
        # res_r collects rightmost chunks (applied first); res_l collects leftmost chunks (applied last)
        la, lb = 1, 0
        ra_, rb_ = 1, 0
        li, ri = l + size, r_inc + size
        while li <= ri:
            if li & 1:
                # li is to the right of previous res_l, so apply li BEFORE res_l: res_l(ra[li](x))
                la, lb = (la * ra[li]) % mod, (la * rb[li] + lb) % mod
                li += 1
            if not (ri & 1):
                # ri is to the left of previous res_r, so apply res_r BEFORE ri: ra[ri](res_r(x))
                ra_, rb_ = (ra[ri] * ra_) % mod, (ra[ri] * rb_ + rb[ri]) % mod
                ri -= 1
            li >>= 1
            ri >>= 1
        # res_r is rightmost (applied first), res_l is leftmost (applied last): res_l(res_r(x))
        return (la * ra_) % mod, (la * rb_ + lb) % mod

    out = []
    for op in ops:
        if op[0] == "set":
            update(pos[op[1]], op[2] % mod, op[3] % mod)
        else:
            u, v, x = op[1], op[2], op[3] % mod
            ua, ub = 1, 0
            va, vb = 1, 0
            while head[u] != head[v]:
                if depth[head[u]] > depth[head[v]]:
                    ca, cb = query_rev(pos[head[u]], pos[u])
                    ua, ub = (ca * ua) % mod, (ca * ub + cb) % mod
                    u = parent[head[u]]
                else:
                    ca, cb = query_fwd(pos[head[v]], pos[v])
                    va, vb = (va * ca) % mod, (va * cb + vb) % mod
                    v = parent[head[v]]
            if depth[u] > depth[v]:
                ca, cb = query_rev(pos[v], pos[u])
            else:
                ca, cb = query_fwd(pos[u], pos[v])
            ua, ub = (ca * ua) % mod, (ca * ub + cb) % mod
            ta, tb = (va * ua) % mod, (va * ub + vb) % mod
            out.append((ta * x + tb) % mod)
    return out


def _ref_tree_path_lazy(n, edges, vals, ops):
    """Tree path-add and path [sum, max] queries."""
    parent, depth, head, pos, _ = _build_hld(n, edges)
    size = 1
    while size < n:
        size <<= 1
    s_sum = [0] * (2 * size)
    s_max = [-10**18] * (2 * size)
    s_len = [0] * (2 * size)
    lazy = [0] * (2 * size)
    for v in range(n):
        idx = size + pos[v]
        s_sum[idx] = vals[v]
        s_max[idx] = vals[v]
        s_len[idx] = 1
    for i in range(size - 1, 0, -1):
        s_sum[i] = s_sum[i * 2] + s_sum[i * 2 + 1]
        s_max[i] = s_max[i * 2] if s_max[i * 2] >= s_max[i * 2 + 1] else s_max[i * 2 + 1]
        s_len[i] = s_len[i * 2] + s_len[i * 2 + 1]

    def apply_node(i, d):
        s_sum[i] += d * s_len[i]
        s_max[i] += d
        lazy[i] += d

    def push(i):
        d = lazy[i]
        if d:
            apply_node(i * 2, d)
            apply_node(i * 2 + 1, d)
            lazy[i] = 0

    def push_path(p):
        for sh in range(size.bit_length() - 1, 0, -1):
            push(p >> sh)

    def pull(p):
        p >>= 1
        while p:
            d = lazy[p]
            s_sum[p] = s_sum[p * 2] + s_sum[p * 2 + 1] + d * s_len[p]
            mx = s_max[p * 2] if s_max[p * 2] >= s_max[p * 2 + 1] else s_max[p * 2 + 1]
            s_max[p] = mx + d
            p >>= 1

    def range_add(l, r_inc, d):
        l0, r0 = l + size, r_inc + size
        li, ri = l0, r0
        while li <= ri:
            if li & 1:
                apply_node(li, d)
                li += 1
            if not (ri & 1):
                apply_node(ri, d)
                ri -= 1
            li >>= 1
            ri >>= 1
        pull(l0)
        pull(r0)

    def range_query(l, r_inc):
        l0, r0 = l + size, r_inc + size
        push_path(l0)
        push_path(r0)
        tot = 0
        mx = -10**18
        li, ri = l0, r0
        while li <= ri:
            if li & 1:
                tot += s_sum[li]
                if s_max[li] > mx:
                    mx = s_max[li]
                li += 1
            if not (ri & 1):
                tot += s_sum[ri]
                if s_max[ri] > mx:
                    mx = s_max[ri]
                ri -= 1
            li >>= 1
            ri >>= 1
        return tot, mx

    out = []
    for op in ops:
        if op[0] == "add":
            u, v, d = op[1], op[2], op[3]
            while head[u] != head[v]:
                if depth[head[u]] < depth[head[v]]:
                    u, v = v, u
                range_add(pos[head[u]], pos[u], d)
                u = parent[head[u]]
            if depth[u] > depth[v]:
                u, v = v, u
            range_add(pos[u], pos[v], d)
        else:
            u, v = op[1], op[2]
            tot, mx = 0, -10**18
            while head[u] != head[v]:
                if depth[head[u]] < depth[head[v]]:
                    u, v = v, u
                s, m = range_query(pos[head[u]], pos[u])
                tot += s
                if m > mx:
                    mx = m
                u = parent[head[u]]
            if depth[u] > depth[v]:
                u, v = v, u
            s, m = range_query(pos[u], pos[v])
            tot += s
            if m > mx:
                mx = m
            out.append([tot, mx])
    return out


def _ref_tree_subtree_and_path(n, edges, vals, ops):
    """Rooted at 0: subtree add + path sum."""
    parent, depth, head, pos, sub = _build_hld(n, edges)
    size = 1
    while size < n:
        size <<= 1
    s_sum = [0] * (2 * size)
    s_len = [0] * (2 * size)
    lazy = [0] * (2 * size)
    for v in range(n):
        idx = size + pos[v]
        s_sum[idx] = vals[v]
        s_len[idx] = 1
    for i in range(size - 1, 0, -1):
        s_sum[i] = s_sum[i * 2] + s_sum[i * 2 + 1]
        s_len[i] = s_len[i * 2] + s_len[i * 2 + 1]

    def apply_node(i, d):
        s_sum[i] += d * s_len[i]
        lazy[i] += d

    def push_path(p):
        for sh in range(size.bit_length() - 1, 0, -1):
            i = p >> sh
            d = lazy[i]
            if d:
                apply_node(i * 2, d)
                apply_node(i * 2 + 1, d)
                lazy[i] = 0

    def pull(p):
        p >>= 1
        while p:
            s_sum[p] = s_sum[p * 2] + s_sum[p * 2 + 1] + lazy[p] * s_len[p]
            p >>= 1

    def range_add(l, r_inc, d):
        l0, r0 = l + size, r_inc + size
        li, ri = l0, r0
        while li <= ri:
            if li & 1:
                apply_node(li, d)
                li += 1
            if not (ri & 1):
                apply_node(ri, d)
                ri -= 1
            li >>= 1
            ri >>= 1
        pull(l0)
        pull(r0)

    def range_sum(l, r_inc):
        l0, r0 = l + size, r_inc + size
        push_path(l0)
        push_path(r0)
        tot = 0
        li, ri = l0, r0
        while li <= ri:
            if li & 1:
                tot += s_sum[li]
                li += 1
            if not (ri & 1):
                tot += s_sum[ri]
                ri -= 1
            li >>= 1
            ri >>= 1
        return tot

    out = []
    for op in ops:
        if op[0] == "add_sub":
            v, d = op[1], op[2]
            range_add(pos[v], pos[v] + sub[v] - 1, d)
        else:
            u, v = op[1], op[2]
            tot = 0
            while head[u] != head[v]:
                if depth[head[u]] < depth[head[v]]:
                    u, v = v, u
                tot += range_sum(pos[head[u]], pos[u])
                u = parent[head[u]]
            if depth[u] > depth[v]:
                u, v = v, u
            tot += range_sum(pos[u], pos[v])
            out.append(tot)
    return out


def _ref_tree_path_maxsub(n, edges, vals, ops):
    """Point add + non-empty max subarray sum along directed path u -> v."""
    parent, depth, head, pos, _ = _build_hld(n, edges)
    NEG = -10**18
    size = 1
    while size < n:
        size <<= 1
    # node tuple: (sum, pref, suff, best)
    tree = [(0, NEG, NEG, NEG)] * (2 * size)
    for v in range(n):
        x = vals[v]
        tree[size + pos[v]] = (x, x, x, x)

    def merge(a, b):
        if a[3] == NEG:
            return b
        if b[3] == NEG:
            return a
        s = a[0] + b[0]
        p = a[1] if a[1] >= a[0] + b[1] else a[0] + b[1]
        sf = b[2] if b[2] >= b[0] + a[2] else b[0] + a[2]
        bt = a[3] if a[3] >= b[3] else b[3]
        cr = a[2] + b[1]
        if cr > bt:
            bt = cr
        return (s, p, sf, bt)

    for i in range(size - 1, 0, -1):
        tree[i] = merge(tree[i * 2], tree[i * 2 + 1])

    def update(p, x):
        i = size + p
        tree[i] = (x, x, x, x)
        i >>= 1
        while i:
            tree[i] = merge(tree[i * 2], tree[i * 2 + 1])
            i >>= 1

    def query(l, r_inc):
        left = (0, NEG, NEG, NEG)
        right = (0, NEG, NEG, NEG)
        li, ri = l + size, r_inc + size
        while li <= ri:
            if li & 1:
                left = merge(left, tree[li])
                li += 1
            if not (ri & 1):
                right = merge(tree[ri], right)
                ri -= 1
            li >>= 1
            ri >>= 1
        return merge(left, right)

    out = []
    for op in ops:
        if op[0] == "set":
            update(pos[op[1]], op[2])
        else:
            u, v = op[1], op[2]
            left = (0, NEG, NEG, NEG)
            right = (0, NEG, NEG, NEG)
            while head[u] != head[v]:
                if depth[head[u]] > depth[head[v]]:
                    seg = query(pos[head[u]], pos[u])
                    rev_seg = (seg[0], seg[2], seg[1], seg[3])
                    left = merge(left, rev_seg)
                    u = parent[head[u]]
                else:
                    seg = query(pos[head[v]], pos[v])
                    right = merge(seg, right)
                    v = parent[head[v]]
            if depth[u] > depth[v]:
                seg = query(pos[v], pos[u])
                left = merge(left, (seg[0], seg[2], seg[1], seg[3]))
            else:
                seg = query(pos[u], pos[v])
                right = merge(seg, right)
            out.append(merge(left, right)[3])
    return out


def _gen_tree(rng, n):
    edges = []
    for i in range(1, n):
        # Mix deep chains and branching for strong HLD coverage
        lo = max(0, i - 4) if rng.random() < 0.35 else 0
        edges.append([rng.randrange(lo, i), i])
    return edges


@_reg("extreme", "oi_tree_hld", "python_backend", "coding_exec")
def oi_tree_hld(r, b, d):
    if b == 0:
        mod = 998244353
        tests = []
        for n, q in ((7, 16), (12, 24), (2000, 2600)):
            edges = _gen_tree(r, n)
            funcs = [[r.randrange(1, 100), r.randrange(0, 100)] for _ in range(n)]
            ops = []
            for _ in range(q):
                if r.random() < 0.4:
                    ops.append(["set", r.randrange(n), r.randrange(1, 100), r.randrange(0, 100)])
                else:
                    ops.append(["eval", r.randrange(n), r.randrange(n), r.randrange(0, 100)])
            tests.append({"args": [n, edges, funcs, ops, mod],
                          "expected": _ref_tree_affine(n, edges, funcs, ops, mod)})
        prompt = (
            "Write a Python function `solve_tree_affine(n, edges, funcs, ops, mod)` (pure stdlib only).\n"
            "You are given an undirected tree on vertices `0..n-1` with edge list `edges`.\n"
            "Each vertex `v` holds an affine function `f_v(x) = (funcs[v][0] * x + funcs[v][1]) % mod`.\n"
            "Process `ops` in order (composition is **NOT commutative**!):\n"
            "- `['set', v, a, b]`: replace `f_v(x)` with `(a * x + b) % mod`.\n"
            "- `['eval', u, v, x]`: follow the unique simple path `p_0=u, p_1, ..., p_k=v`, "
            "computing `y = x % mod`, then `y = f_{p_i}(y)` for `i=0..k`, and append the final `y`.\n"
            "Return the list of outputs for all `'eval'` queries. Must handle `n=2000, len(ops)=2600` well under 3s.\n"
            "Return ONLY the Python code."
        )
        return dict(kind="code_exec", prompt=prompt, gold=None,
                    spec={"func": "solve_tree_affine", "tests": tests})
    tests = []
    for n, q in ((7, 16), (12, 24), (2000, 2600)):
        edges = _gen_tree(r, n)
        vals = [r.randrange(-50, 51) for _ in range(n)]
        ops = []
        for _ in range(q):
            if r.random() < 0.45:
                ops.append(["add", r.randrange(n), r.randrange(n), r.randrange(-20, 21)])
            else:
                ops.append(["query", r.randrange(n), r.randrange(n)])
        tests.append({"args": [n, edges, vals, ops],
                      "expected": _ref_tree_path_lazy(n, edges, vals, ops)})
    prompt = (
        "Write a Python function `solve_tree_path_lazy(n, edges, vals, ops)` (pure stdlib only).\n"
        "You are given a tree on vertices `0..n-1` (`edges`) with initial integer node values `vals`.\n"
        "Process `ops` in order:\n"
        "- `['add', u, v, delta]`: add `delta` to every vertex on the unique path between `u` and `v` (inclusive).\n"
        "- `['query', u, v]`: append `[path_sum, path_max]` over all vertices on the path between `u` and `v` (inclusive).\n"
        "Return the list of `[sum, max]` pairs. Must handle `n=2000, len(ops)=2600` well under 3s.\n"
        "Return ONLY the Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=None,
                spec={"func": "solve_tree_path_lazy", "tests": tests})


@_reg("extreme_cal", "cal_oi_tree_hld", "python_backend", "coding_exec")
def cal_oi_tree_hld(r, b, d):
    if b == 0:
        tests = []
        for n, q in ((7, 16), (12, 24), (2000, 2600)):
            edges = _gen_tree(r, n)
            vals = [r.randrange(-50, 51) for _ in range(n)]
            ops = []
            for _ in range(q):
                if r.random() < 0.45:
                    ops.append(["add_sub", r.randrange(n), r.randrange(-20, 21)])
                else:
                    ops.append(["query", r.randrange(n), r.randrange(n)])
            tests.append({"args": [n, edges, vals, ops],
                          "expected": _ref_tree_subtree_and_path(n, edges, vals, ops)})
        prompt = (
            "Write a Python function `solve_tree_sub_path(n, edges, vals, ops)` (pure stdlib only).\n"
            "You are given a tree on vertices `0..n-1` **rooted at `0`** with initial integer node values `vals`.\n"
            "Process `ops` in order:\n"
            "- `['add_sub', v, delta]`: add `delta` to every vertex in the subtree of `v` (including `v`).\n"
            "- `['query', u, v]`: append the integer sum of values on the unique path between `u` and `v` (inclusive).\n"
            "Return the list of sums. Must handle `n=2000, len(ops)=2600` well under 3s.\n"
            "Return ONLY the Python code."
        )
        return dict(kind="code_exec", prompt=prompt, gold=None,
                    spec={"func": "solve_tree_sub_path", "tests": tests})
    tests = []
    for n, q in ((7, 16), (12, 24), (2000, 2600)):
        edges = _gen_tree(r, n)
        vals = [r.randrange(-50, 51) for _ in range(n)]
        ops = []
        for _ in range(q):
            if r.random() < 0.4:
                ops.append(["set", r.randrange(n), r.randrange(-50, 51)])
            else:
                ops.append(["maxsub", r.randrange(n), r.randrange(n)])
        tests.append({"args": [n, edges, vals, ops],
                      "expected": _ref_tree_path_maxsub(n, edges, vals, ops)})
    prompt = (
        "Write a Python function `solve_tree_path_maxsub(n, edges, vals, ops)` (pure stdlib only).\n"
        "You are given a tree on vertices `0..n-1` (`edges`) with initial integer node values `vals`.\n"
        "Process `ops` in order:\n"
        "- `['set', v, new_val]`: set vertex `v`'s value to `new_val`.\n"
        "- `['maxsub', u, v]`: append the maximum sum of any **non-empty** contiguous subsequence of values along the unique path `u -> v`.\n"
        "Return the list of integers. Must handle `n=2000, len(ops)=2600` well under 3s.\n"
        "Return ONLY the Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=None,
                spec={"func": "solve_tree_path_maxsub", "tests": tests})


# =====================================================================
# 5. NoLiMa-Style Zero-Literal-Overlap Long Context (~115k chars)
# =====================================================================

_NOLIMA_NOISE = [
    "Routine ledger snapshot completed; reconciliation queue holds zero variance items across regional books.",
    "Quarterly stationery inventory audited; printer cartridge reserves cover eleven operating weeks.",
    "Internal shuttle timetable shifted by four minutes at the western depot following resurfacing work.",
    "Catering supplier confirmed compostable sleeve delivery for the Tuesday briefing lounge.",
    "Archived PDF scans from the municipal permit binder passed checksum validation overnight.",
    "Facility carpentry crew replaced worn brass kick-plates along the mezzanine stairwell.",
    "Standard payroll batch exported without manual adjustments for salaried engineering cohorts.",
    "Botanical planter maintenance schedule moved from Wednesday mornings to Friday afternoons.",
]

_NOLIMA_EXT_SPECS = [
    # (key, question_clue, needle_template, val_range) — strictly NO shared content words between clue & needle!
    ("harbor_outage_min", "longest disruption at a Nordic maritime gateway",
     "Oslo fjord dockyard link went dark for {v} minutes before backup microwave routing restored telemetry.", (29, 97)),
    ("chiller_cost_k", "financial damage caused by a midnight refrigeration excursion",
     "At 01:14 in Sub-Basement B, a glycol valve stuck open; resulting spoilage totaled ${v},000 in write-offs.", (112, 488)),
    ("aerial_alt_ft", "peak altitude reached during the alpine glider sortie",
     "Pilot H. Lindstrom logged a thermic climb to {v} feet above the Matterhorn ridge line.", (11200, 16900)),
    ("kiln_temp_c", "operating heat setting for the porcelain firing cycle",
     "Master potter Sato held the stoneware chamber steady at {v} C through the glaze vitrification soak.", (1180, 1345)),
    ("vineyard_ha", "hectares planted across the Iberian coastal estate",
     "Agronomists surveyed {v} ha of terraced Albarino vines along the Galician hillside.", (41, 189)),
    ("bridge_span_m", "horizontal gap cleared by the timber footbridge",
     "Surveyors stretched the laminated-spruce walkway across a {v} meter ravine above the creek.", (34, 96)),
    ("alloy_pct", "tin concentration in the bell-foundry bronze melt",
     "Metallurgist Brenner poured a casting batch containing {v}% cassiterite-derived metal into the clay mold.", (17, 26)),
    ("manuscript_yr", "year the monastic herbal codex was bound",
     "Curators radiocarbon-dated the calfskin vellum volume of medicinal plants to {v} CE.", (1381, 1496)),
]

_NOLIMA_CAL_SPECS = [
    ("canal_depth_cm", "minimum draft measured inside the Flemish waterway lock",
     "Bargemaster Peeters chalked {v} centimeters on the sluice sill near Bruges after spring dredging.", (185, 340)),
    ("observatory_mm", "aperture diameter of the Atacama optical instrument",
     "Astrophysicist Mendez collimated the primary parabolic glass mirror at {v} millimeters width.", (620, 980)),
    ("locomotive_psi", "boiler pressure sustained on the steep mountain grade",
     "Fireman Novak watched the brass gauge steady at {v} pounds per square inch climbing the pass.", (195, 275)),
    ("granary_tons", "grain tonnage stowed inside the Prairie concrete silo",
     "Inspector Halvorsen stamped the manifest for {v} metric tonnes of winter durum harvest.", (420, 890)),
    ("cello_hz", "reference concert pitch adopted by the Baroque ensemble",
     "Harpsichordist Duval tuned the gut strings to A={v} cycles per second before rehearsal.", (412, 444)),
    ("quarry_depth_m", "vertical drop from rim to floor of the marble pit",
     "Geologist Conti measured {v} meters straight down to the flooded Carrara bench.", (58, 142)),
    ("bakery_batch", "loaves removed from the brick hearth before dawn",
     "Apprentice Klein stacked {v} sourdough boules onto cooling racks by 05:30.", (130, 390)),
    ("tidal_range_dm", "vertical swing between high and low water in the estuary",
     "Hydrographer Moreau recorded a {v}-decimeter shift along the Brittany quay marker.", (48, 118)),
]


def _build_nolima_case(r, b, specs, target_chars=115_000):
    gold = {}
    needles = []
    for key, clue, tpl, (lo, hi) in specs:
        v = r.randrange(lo, hi + 1)
        if b == 1 and v % 2 == 0:
            v += 1 if v < hi else -1
        gold[key] = v
        # Add one slightly smaller decoy line for b==0 on the first clue? No — keep exact single-fact semantic lookup
        needles.append(tpl.format(v=v))
    r.shuffle(needles)
    chunks = []
    total = 0
    idx = 0
    while total < target_chars:
        line = f"[NOTE-{idx:04d}] " + r.choice(_NOLIMA_NOISE) + " " + r.choice(_NOLIMA_NOISE)
        chunks.append(line)
        total += len(line) + 1
        idx += 1
    # Spread all 8 semantic needles across the entire haystack (never clustered)
    n_chunks = len(chunks)
    for ni, nd in enumerate(needles):
        pos = int(((ni + 0.5) / len(needles)) * n_chunks)
        pos = max(1, min(n_chunks - 2, pos + r.randrange(-8, 9)))
        chunks[pos] = f"[NOTE-{pos:04d}] " + nd
    q_lines = "\n".join(f'- `"{key}"`: integer value for the {clue}' for key, clue, _, _ in specs)
    prompt = (
        f"Read the entire operational archive below (~{total // 1000}k chars). Eight specific facts are buried inside "
        "unrelated notes using **paraphrased language** (do not expect literal keyword matches).\n"
        "Extract ALL 8 integer values and return them as a strict JSON object with these exact keys:\n"
        f"{q_lines}\n"
        "Return ONLY the JSON object."
    )
    return dict(kind="json", prompt=prompt + "\n\n" + "\n".join(chunks), gold=gold)


@_reg("extreme", "nolima_semantic_8", "grounding", "grounding")
def nolima_semantic_8(r, b, d):
    return _build_nolima_case(r, b, _NOLIMA_EXT_SPECS)


@_reg("extreme_cal", "cal_nolima_semantic_8", "grounding", "grounding")
def cal_nolima_semantic_8(r, b, d):
    return _build_nolima_case(r, b, _NOLIMA_CAL_SPECS)


# =====================================================================
# 6. 8-Needle MRCR-Style Multi-Round Coreference State (~115k chars)
# =====================================================================

def _build_mrcr_case(r, b, prefix, target_chars=115_000):
    names = [f"{prefix}-{i:02d}" for i in range(1, 9)]
    # Each needle gets 5 active revisions (seq-ordered!) plus 2 retracted/draft decoys
    history = {nm: [] for nm in names}
    entries = []
    seq = 100
    for round_idx in range(5):
        order = list(names)
        r.shuffle(order)
        for nm in order:
            seq += r.randrange(3, 17)
            val = f"{r.choice(('k', 'v', 'r', 'm'))}{r.randrange(1000, 9999)}"
            history[nm].append((seq, val))
            entries.append((seq, json.dumps({
                "seq": seq, "entity": nm, "status": "active", "rev": round_idx + 1, "token": val,
                "msg": f"Promoted configuration snapshot for {nm}.",
            })))
            if r.random() < 0.45:
                dseq = seq + 1
                dval = f"x{r.randrange(1000, 9999)}"
                entries.append((dseq, json.dumps({
                    "seq": dseq, "entity": nm, "status": r.choice(("draft", "retracted")),
                    "rev": round_idx + 1, "token": dval,
                    "msg": f"Superseded {nm} candidate; ignore.",
                })))
    # Mix lookback offsets k (0 = latest active, 1 = 2nd-to-last, 2 = 3rd-to-last)
    offsets = [0, 1, 2, 1, 2, 0, 1, 2] if b == 0 else [2, 0, 1, 2, 0, 2, 1, 0]
    r.shuffle(offsets)
    query_map = {nm: off for nm, off in zip(names, offsets)}
    gold = {nm: history[nm][-1 - off][1] for nm, off in query_map.items()}

    # Pad with realistic lookalike sibling entities as noise (~115k chars)
    noise_names = [f"{prefix}-9{i}" for i in range(1, 7)] + [f"{prefix}x-0{i}" for i in range(1, 7)]
    total = sum(len(s) + 1 for _, s in entries)
    while total < target_chars:
        nseq = r.randrange(10, 5000)
        nnm = r.choice(noise_names)
        line = json.dumps({
            "seq": nseq, "entity": nnm, "status": r.choice(("active", "draft", "archived")),
            "rev": r.randrange(1, 9), "token": f"n{r.randrange(1000, 9999)}",
            "msg": "Background replica sync checkpoint; unrelated to requested cohort.",
        })
        entries.append((nseq, line))
        total += len(line) + 1
    # Shuffle lines so the model must sort active entries by integer `seq` per entity!
    r.shuffle(entries)
    labels = {0: "LATEST (1st from last)", 1: "2nd-to-last", 2: "3rd-to-last"}
    reqs = "\n".join(f'- `"{nm}"`: {labels[query_map[nm]]} **active** `token`' for nm in names)
    prompt = (
        f"Scan this entire UNSORTED JSONL revision log (~{total // 1000}k chars; lines are shuffled — "
        "order each entity's entries strictly by integer `seq`!).\n"
        "Consider ONLY entries with `\"status\": \"active\"` (ignore `draft`, `retracted`, `archived`).\n"
        "Watch out for lookalike distractor entities (`-9x`, `x-0x`).\n"
        "Return a strict JSON object mapping each of the 8 requested entities to its requested active `token`:\n"
        f"{reqs}\n"
        "Return ONLY the JSON object."
    )
    return dict(kind="json", prompt=prompt + "\n\n```jsonl\n" + "\n".join(s for _, s in entries) + "\n```", gold=gold)


@_reg("extreme", "mrcr_8needle_state", "agentic_planner", "agentic_tools")
def mrcr_8needle_state(r, b, d):
    return _build_mrcr_case(r, b, "svc-a")


@_reg("extreme_cal", "cal_mrcr_8needle_state", "agentic_planner", "agentic_tools")
def cal_mrcr_8needle_state(r, b, d):
    return _build_mrcr_case(r, b, "shard-k")
