"""Hardened paired families (v3) integrated directly into `core` for `extreme` and `extreme-cal`.

Adds 6 contamination-free, procedurally generated tasks (+12 tasks) to each
suite, bringing both `extreme` and `extreme-cal` to 64 core tasks (32 families)
with exact 1:1 area/category parity and zero overlap (`tier="core"`):

1. `arc_rule_compose` / `cal_arc_rule_compose`          (reasoning, variable-size / 8x8 ARC-AGI-2)
2. `vision_arc_compose` / `cal_vision_arc_compose`      (multimodal, 4-quadrant / bbox PNG ARC-AGI-2)
3. `oi_dsu_rollback` / `cal_oi_dsu_rollback`            (coding_exec, GF(2) XOR-basis rollback / dynamic MSF)
4. `oi_tree_hld` / `cal_oi_tree_hld`                    (coding_exec, dynamic Link-Cut affine / tree path k-th w/ updates)
5. `nolima_semantic_8` / `cal_nolima_semantic_8`        (grounding, multi-hop zero-overlap w/ decoys & revisions)
6. `mrcr_8needle_state` / `cal_mrcr_8needle_state`      (agentic_tools, coupled 8-needle swap/clone/revert MRCR)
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
            case["tier"] = "core"
            case["cap"] = DEFAULT_CAP
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# Grid / ARC-AGI-2-Style Hardened Compositional Helpers
# =====================================================================

def _copy_grid(g):
    return [list(row) for row in g]


def _rot90_cw(g):
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _transpose(g):
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _gravity_right(g):
    out = []
    for row in g:
        nz = [v for v in row if v != 0]
        out.append([0] * (len(row) - len(nz)) + nz)
    return out


def _gravity_down(g):
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        for i, v in enumerate(reversed(nz)):
            out[h - 1 - i][c] = v
    return out


def _components(g):
    """Return list of (color, [(r, c), ...]) for 4-connected nonzero components."""
    h, w = len(g), len(g[0])
    seen = [[False] * w for _ in range(h)]
    comps = []
    for r in range(h):
        for c in range(w):
            if g[r][c] != 0 and not seen[r][c]:
                col = g[r][c]
                q = deque([(r, c)])
                seen[r][c] = True
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] == col:
                            seen[nr][nc] = True
                            q.append((nr, nc))
                comps.append((col, cells))
    return comps


def _arc_ext_b0(g):
    """Variable-size output:
    1. Find unique largest 4-connected nonzero component (tie -> lowest color) and crop its bounding box.
    2. Fill 0-cells inside the bbox with the color of the smallest other component (tie -> lowest color).
    3. If component count is odd, flip horizontally; else flip vertically.
    4. Rotate 90° CW if bbox cell count (h*w) is even.
    """
    comps = _components(g)
    if len(comps) < 2:
        return [[0]]
    big_col, big = max(comps, key=lambda x: (len(x[1]), -x[0]))
    others = [x for x in comps if x[1] is not big]
    small_col, _ = min(others, key=lambda x: (len(x[1]), x[0]))
    r0 = min(r for r, _ in big)
    r1 = max(r for r, _ in big)
    c0 = min(c for _, c in big)
    c1 = max(c for _, c in big)
    bset = set(big)
    box = [[big_col if (r, c) in bset else small_col for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]
    if len(comps) % 2 == 1:
        box = [list(reversed(row)) for row in box]
    else:
        box = list(reversed(box))
    if (len(box) * len(box[0])) % 2 == 0:
        box = _rot90_cw(box)
    return box


def _arc_ext_b1(g):
    """8x8 rule:
    1. Mark every nonzero cell that has BOTH at least one horizontal AND at least one vertical same-color neighbor as 9.
    2. Gravity right per row.
    3. Transpose.
    4. Reverse the row order of any row containing a 9 (swap r with h-1-r among those rows? Simpler: reverse rows that contain 9).
    """
    h, w = len(g), len(g[0])
    s1 = _copy_grid(g)
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v == 0:
                continue
            has_h = (c > 0 and g[r][c - 1] == v) or (c + 1 < w and g[r][c + 1] == v)
            has_v = (r > 0 and g[r - 1][c] == v) or (r + 1 < h and g[r + 1][c] == v)
            if has_h and has_v:
                s1[r][c] = 9
    s2 = _transpose(_gravity_right(s1))
    return [list(reversed(row)) if 9 in row else list(row) for row in s2]


def _arc_cal_b0(g):
    """Variable-size output: extract smallest component's bbox (tie -> largest color), fill 0s with largest other component color, rotate 90° CW if total nonzero cells is odd, else 180°."""
    comps = _components(g)
    if len(comps) < 2:
        return [[0]]
    sm_col, sm = min(comps, key=lambda x: (len(x[1]), -x[0]))
    others = [x for x in comps if x[1] is not sm]
    big_col, _ = max(others, key=lambda x: (len(x[1]), x[0]))
    r0 = min(r for r, _ in sm)
    r1 = max(r for r, _ in sm)
    c0 = min(c for _, c in sm)
    c1 = max(c for _, c in sm)
    sset = set(sm)
    box = [[sm_col if (r, c) in sset else big_col for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]
    nz_tot = sum(1 for row in g for v in row if v != 0)
    if nz_tot % 2 == 1:
        box = _rot90_cw(box)
    else:
        box = [list(reversed(row)) for row in reversed(box)]
    return box


def _arc_cal_b1(g):
    """8x8 rule:
    1. Any 0-cell with >= 2 distinct nonzero orthogonal neighbor colors becomes 8.
    2. Gravity down per column.
    3. Swap every adjacent pair of rows (0<->1, 2<->3, 4<->5, 6<->7).
    4. Any cell equal to its diagonally opposite neighbor (h-1-r, w-1-c) and nonzero becomes 7.
    """
    h, w = len(g), len(g[0])
    s1 = _copy_grid(g)
    for r in range(h):
        for c in range(w):
            if g[r][c] == 0:
                cols = {g[r + dr][c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != 0}
                if len(cols) >= 2:
                    s1[r][c] = 8
    s2 = _gravity_down(s1)
    s3 = []
    for r in range(0, h, 2):
        s3.append(list(s2[r + 1]))
        s3.append(list(s2[r]))
    out = _copy_grid(s3)
    for r in range(h):
        for c in range(w):
            if s3[r][c] != 0 and s3[r][c] == s3[h - 1 - r][w - 1 - c]:
                out[r][c] = 7
    return out


def _fmt_grid_text(g):
    return "\n".join(" ".join(str(x) for x in row) for row in g)


def _sample_arc_ext_b0(r):
    size = 8
    g = [[0] * size for _ in range(size)]
    # Plant one clear largest non-rectangular shape + 2..3 smaller components
    colors = r.sample([1, 2, 3, 4, 5, 6], 4)
    big_c = colors[0]
    r0, c0 = r.randrange(0, 4), r.randrange(0, 4)
    bh, bw = r.randrange(3, 5), r.randrange(3, 5)
    # Build connected L/U/T shape spanning full bbox
    for c in range(c0, c0 + bw):
        g[r0][c] = big_c
    for rr in range(r0, r0 + bh):
        g[rr][c0] = big_c
    if r.random() < 0.7:
        for rr in range(r0, r0 + bh):
            if rr % 2 == 0 or r.random() < 0.5:
                g[rr][c0 + bw - 1] = big_c
    # Add 2..3 smaller distinct-size components safely separated
    for ci, sz in enumerate(r.sample([1, 2, 3], r.choice([2, 3]))):
        col = colors[ci + 1]
        for _ in range(30):
            sr, sc = r.randrange(size), r.randrange(size)
            pts = [(sr, sc)]
            for k in range(1, sz):
                if sc + k < size:
                    pts.append((sr, sc + k))
            if len(pts) == sz and all(g[pr][pc] == 0 for pr, pc in pts):
                for pr, pc in pts:
                    g[pr][pc] = col
                break
    return g


def _sample_arc_ext_b1(r):
    size = 8
    g = [[0] * size for _ in range(size)]
    colors = [1, 2, 3, 4, 5]
    # Plant 2..3 L-corners so rule 1 (has_h AND has_v -> 9) fires on every example
    for _ in range(r.randrange(2, 4)):
        col = r.choice(colors)
        rr, cc = r.randrange(1, size - 1), r.randrange(1, size - 1)
        g[rr][cc] = col
        g[rr + r.choice((-1, 1))][cc] = col
        g[rr][cc + r.choice((-1, 1))] = col
    # Plant 1 straight 3-in-a-row line so `has_h AND has_v` is visibly distinct from `deg >= 2`
    col = r.choice(colors)
    if r.random() < 0.5:
        rr, cc = r.randrange(size), r.randrange(size - 2)
        for k in range(3):
            if g[rr][cc + k] == 0:
                g[rr][cc + k] = col
    else:
        rr, cc = r.randrange(size - 2), r.randrange(size)
        for k in range(3):
            if g[rr + k][cc] == 0:
                g[rr + k][cc] = col
    for _ in range(r.randrange(10, 16)):
        g[r.randrange(size)][r.randrange(size)] = r.choice(colors)
    return g


def _has_straight_deg2_noncorner(g):
    """True iff g has a nonzero cell with >=2 orthogonal same-color neighbors in ONE axis only."""
    h, w = len(g), len(g[0])
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v == 0:
                continue
            nh = (c > 0 and g[r][c - 1] == v) + (c + 1 < w and g[r][c + 1] == v)
            nv = (r > 0 and g[r - 1][c] == v) + (r + 1 < h and g[r + 1][c] == v)
            if (nh >= 2 and nv == 0) or (nv >= 2 and nh == 0):
                return True
    return False


def _has_corner_hv(g):
    """True iff g has a nonzero cell with BOTH horizontal and vertical same-color neighbors."""
    h, w = len(g), len(g[0])
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v == 0:
                continue
            has_h = (c > 0 and g[r][c - 1] == v) or (c + 1 < w and g[r][c + 1] == v)
            has_v = (r > 0 and g[r - 1][c] == v) or (r + 1 < h and g[r + 1][c] == v)
            if has_h and has_v:
                return True
    return False


def _make_arc_text_case(r, rule_fn, sampler, n_ex=4, require_examples=None):
    for _outer in range(40):
        examples = []
        for _ in range(n_ex):
            for _try in range(80):
                inp = sampler(r)
                out = rule_fn(inp)
                if out != inp and len(out) >= 2 and len(out[0]) >= 2 and any(v != 0 for row in out for v in row):
                    examples.append((inp, out))
                    break
        if len(examples) == n_ex and (require_examples is None or require_examples(examples)):
            break
    while True:
        test_in = sampler(r)
        test_out = rule_fn(test_in)
        if test_out != test_in and len(test_out) >= 2 and len(test_out[0]) >= 2 and all(test_in != ex[0] for ex in examples):
            break
    lines = ["Infer the exact deterministic grid-transformation rule from the input -> output training examples (values 0..9, 0 is background; output dimensions may differ from input dimensions), then apply it to the TEST grid.\n"]
    for idx, (inp, out) in enumerate(examples, 1):
        lines.append(f"Example {idx} IN:\n{_fmt_grid_text(inp)}\nExample {idx} OUT:\n{_fmt_grid_text(out)}\n")
    lines.append(f"TEST IN:\n{_fmt_grid_text(test_in)}\n")
    lines.append("Return ONLY the TEST output grid as a strict JSON 2D array of integers (e.g. `[[0,1],[2,3]]`).")
    return dict(kind="json", prompt="\n".join(lines), gold=test_out)


def _req_arc_ext_b1(examples):
    """Ensure training examples disambiguate `has_h AND has_v` from `deg >= 2`."""
    n_corner = sum(1 for inp, _ in examples if _has_corner_hv(inp))
    n_straight = sum(1 for inp, _ in examples if _has_straight_deg2_noncorner(inp))
    return n_corner >= 3 and n_straight >= 2


@_reg("extreme", "arc_rule_compose", "deep_reasoning", "reasoning")
def arc_rule_compose(r, b, d):
    if b == 0:
        return _make_arc_text_case(r, _arc_ext_b0, _sample_arc_ext_b0)
    return _make_arc_text_case(r, _arc_ext_b1, _sample_arc_ext_b1, require_examples=_req_arc_ext_b1)


def _sample_arc_cal_b0(r):
    """Sample varied smallest + larger polyominoes exercising both even/odd total nonzeros and varied bboxes."""
    size = 8
    g = [[0] * size for _ in range(size)]
    colors = r.sample([1, 2, 3, 4, 5, 6], 3)
    small_shapes = (
        ((0, 0), (1, 0), (1, 1)),
        ((0, 0), (0, 1), (1, 1), (2, 1)),
        ((0, 1), (1, 0), (1, 1), (1, 2)),
        ((0, 0), (0, 1), (1, 0), (1, 1)),
    )
    big_shapes = (
        ((0, 0), (0, 1), (0, 2), (1, 0), (2, 0)),
        ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)),
        ((0, 0), (0, 1), (0, 2), (1, 1), (2, 0), (2, 1), (2, 2)),
        ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 2)),
    )
    s_shape = r.choice(small_shapes)
    b_shape = r.choice(big_shapes)
    sc_col, bc_col = colors[0], colors[1]
    sr, sc = r.randrange(0, 2), r.randrange(0, 2)
    for dr, dc in s_shape:
        g[sr + dr][sc + dc] = sc_col
    br, bc = r.randrange(4, 6), r.randrange(4, 6)
    for dr, dc in b_shape:
        if br + dr < size and bc + dc < size:
            g[br + dr][bc + dc] = bc_col
    return g


@_reg("extreme_cal", "cal_arc_rule_compose", "deep_reasoning", "reasoning")
def cal_arc_rule_compose(r, b, d):
    if b == 0:
        return _make_arc_text_case(r, _arc_cal_b0, _sample_arc_cal_b0)
    return _make_arc_text_case(r, _arc_cal_b1, _sample_arc_ext_b1)


# =====================================================================
# 2. Visual ARC-AGI-2-Style Hardened PNG Puzzles (multimodal)
# =====================================================================

def _vis_quad_xor_transform(g, flip_q2=True, rot_q4=True, cal_mode=False):
    """Input: 9x9 grid split by gray(9) cross at row=4, col=4 into four 4x4 quadrants.
    Compositional visual rule (v3):
      Extreme (cal_mode=False):
        TL=identity, TR=transpose, BL=flipV, BR=rot180
        0 hits -> 0, 1 hit -> (c % 5) + 1, 2 hits -> 4 (yellow), >=3 hits -> 6 (cyan)
        Post-step: if count(4) is odd -> rot90_cw, else flipH.
      Cal (cal_mode=True):
        TL=flipH, TR=rot90_cw, BL=transpose, BR=identity
        0 hits -> 0, 1 hit -> (c % 5) + 1, 2 hits -> 4 (yellow), >=3 hits -> 5 (purple)
        Post-step: if count(4) is odd -> flipV, else rot180.
    """
    q_tl = [[g[r][c] for c in range(4)] for r in range(4)]
    q_tr = [[g[r][c] for c in range(5, 9)] for r in range(4)]
    q_bl = [[g[r][c] for c in range(4)] for r in range(5, 9)]
    q_br = [[g[r][c] for c in range(5, 9)] for r in range(5, 9)]
    if cal_mode:
        q_tl = [list(reversed(row)) for row in q_tl]
        q_tr = _rot90_cw(q_tr)
        q_bl = _transpose(q_bl)
    else:
        if flip_q2:
            q_tr = _transpose(q_tr)
        q_bl = list(reversed(q_bl))
        if rot_q4:
            q_br = [list(reversed(row)) for row in reversed(q_br)]
    multi3_col = 5 if cal_mode else 6
    out = [[0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            hits = [q[r][c] for q in (q_tl, q_tr, q_bl, q_br) if q[r][c] != 0]
            if len(hits) == 1:
                out[r][c] = (hits[0] % 5) + 1
            elif len(hits) == 2:
                out[r][c] = 4
            elif len(hits) >= 3:
                out[r][c] = multi3_col
    c4 = sum(1 for row in out for v in row if v == 4)
    if cal_mode:
        if c4 % 2 == 1:
            out = list(reversed(out))
        else:
            out = [list(reversed(row)) for row in reversed(out)]
    else:
        if c4 % 2 == 1:
            out = _rot90_cw(out)
        else:
            out = [list(reversed(row)) for row in out]
    return out


def _vis_asym_crop(g, rot_cw=True):
    """Input: 8x8 with 3 distinct colored components: 2 symmetric (H, V, or 180-rot), 1 strictly asymmetric.
    Output: cropped bbox of the asymmetric component:
      - foreground color swapped with SMALLEST other component's color (tie -> lowest color)
      - 0-cells inside bbox filled with LARGEST other component's color (tie -> highest color)
      - rotated 90° CW if bbox cell count (h*w) is even (or 180° if not rot_cw), else flipped vertically.
    """
    comps = _components(g)
    def crop(cells, col):
        r0 = min(r for r, _ in cells); r1 = max(r for r, _ in cells)
        c0 = min(c for _, c in cells); c1 = max(c for _, c in cells)
        s = set(cells)
        return [[col if (r, c) in s else 0 for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]
    def is_sym(box):
        h_flip = [list(reversed(row)) for row in box]
        v_flip = list(reversed(box))
        r180 = [list(reversed(row)) for row in reversed(box)]
        return box == h_flip or box == v_flip or box == r180
    asyms = [(col, cells, crop(cells, col)) for col, cells in comps if not is_sym(crop(cells, col))]
    if len(asyms) != 1 or len(comps) < 3:
        return [[0]]
    col, cells, box = asyms[0]
    others = [(oc, ocells) for oc, ocells in comps if ocells is not cells]
    sm_col = min(others, key=lambda x: (len(x[1]), x[0]))[0]
    lg_col = max(others, key=lambda x: (len(x[1]), x[0]))[0]
    box = [[lg_col if v == 0 else sm_col for v in row] for row in box]
    if (len(box) * len(box[0])) % 2 == 0:
        return _rot90_cw(box) if rot_cw else [list(reversed(row)) for row in reversed(box)]
    return list(reversed(box)) if rot_cw else [list(reversed(row)) for row in box]


def _samp_quad9(rng):
    g = [[0] * 9 for _ in range(9)]
    for i in range(9):
        g[4][i] = 9
        g[i][4] = 9
    quads = ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 5))
    for r0, c0, col in quads:
        for _ in range(rng.randrange(3, 6)):
            g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
    return g


def _samp_asym8(rng):
    sym_shapes = [
        [(0, 0), (0, 1), (1, 0), (1, 1)],         # 2x2 square (symmetric)
        [(0, 1), (1, 0), (1, 1), (1, 2)],         # T (H-symmetric)
        [(0, 0), (0, 1), (0, 2)],                 # bar (both)
    ]
    asym_shapes = [
        [(0, 0), (1, 0), (2, 0), (2, 1)],         # L (asymmetric)
        [(0, 0), (1, 0), (1, 1), (1, 2), (2, 1)], # F-pentomino (strictly asymmetric)
        [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)], # stair (asymmetric)
    ]
    while True:
        g = [[0] * 8 for _ in range(8)]
        cols = rng.sample([1, 2, 3, 5], 3)
        ok = True
        for ci, shape in enumerate([rng.choice(asym_shapes), rng.choice(sym_shapes), rng.choice(sym_shapes)]):
            placed = False
            mr = max(r for r, _ in shape)
            mc = max(c for _, c in shape)
            for _ in range(40):
                r0 = rng.randrange(0, 8 - mr)
                c0 = rng.randrange(0, 8 - mc)
                pts = [(r0 + dr, c0 + dc) for dr, dc in shape]
                # Ensure 1-cell clearance from all existing nonzero cells
                if all(
                    g[pr + dr][pc + dc] == 0
                    for pr, pc in pts
                    for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if 0 <= pr + dr < 8 and 0 <= pc + dc < 8
                ):
                    for pr, pc in pts:
                        g[pr][pc] = cols[ci]
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok:
            return g


def _asym_example_traits(g, rot_cw=True):
    """Return (is_even_area, odd_disambig_orient, smaller_has_higher_color) for _vis_asym_crop."""
    comps = _components(g)
    def crop(cells, col):
        r0 = min(r for r, _ in cells); r1 = max(r for r, _ in cells)
        c0 = min(c for _, c in cells); c1 = max(c for _, c in cells)
        s = set(cells)
        return [[col if (r, c) in s else 0 for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]
    def is_sym(box):
        h_flip = [list(reversed(row)) for row in box]
        v_flip = list(reversed(box))
        r180 = [list(reversed(row)) for row in reversed(box)]
        return box == h_flip or box == v_flip or box == r180
    asyms = [(col, cells, crop(cells, col)) for col, cells in comps if not is_sym(crop(cells, col))]
    if len(asyms) != 1 or len(comps) < 3:
        return (False, False, False)
    _, cells, box = asyms[0]
    area = len(box) * len(box[0])
    is_even = (area % 2 == 0)
    if rot_cw:
        odd_disambig = (not is_even) and (list(reversed(box)) != _rot90_cw(box))
    else:
        r180 = [list(reversed(row)) for row in reversed(box)]
        h_flip = [list(reversed(row)) for row in box]
        odd_disambig = (not is_even) and (h_flip != r180)
    others = [(oc, len(ocells)) for oc, ocells in comps if ocells is not cells]
    others.sort(key=lambda x: (x[1], x[0]))
    smaller_has_higher_color = (others[0][1] < others[-1][1]) and (others[0][0] > others[-1][0])
    return (is_even, odd_disambig, smaller_has_higher_color)


def _req_vis_asym(rot_cw):
    """Ensure 3 training examples disambiguate BOTH even/odd orientation AND size-vs-color-ID."""
    def _check(examples):
        traits = [_asym_example_traits(inp, rot_cw=rot_cw) for inp, _ in examples]
        return (
            any(t[0] for t in traits)      # at least 1 even-area example (rot90_cw / rot180)
            and any(t[1] for t in traits)  # at least 1 odd-area example where flip != rot
            and any(t[2] for t in traits)  # at least 1 example where smaller component has higher color ID
        )
    return _check


def _req_vis_quad(examples):
    """Ensure 3 training examples show both even and odd yellow(4) parity."""
    parities = {sum(1 for row in out for v in row if v == 4) % 2 for _, out in examples}
    return len(parities) == 2


def _make_vis_arc_case(r, rule_fn, sampler, title, require_examples=None):
    for _outer in range(120):
        examples = []
        for _ in range(3):
            for _try in range(60):
                inp = sampler(r)
                out = rule_fn(inp)
                if out != inp and any(v != 0 for row in out for v in row):
                    examples.append((inp, out))
                    break
        if len(examples) == 3 and (require_examples is None or require_examples(examples)):
            break
    while True:
        test_in = sampler(r)
        test_out = rule_fn(test_in)
        if test_out != test_in and any(v != 0 for row in test_out for v in row) and all(test_in != ex[0] for ex in examples):
            break
    data_url = render_arc_puzzle_png(examples, test_in, cell_px=34, title=title)
    prompt = (
        "Look at the attached visual grid puzzle PNG (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
        "Color codes (also shown in the image legend): "
        "`0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan, `9`=gray.\n"
        "Output dimensions may differ from input dimensions! Infer the exact deterministic rule and return the TEST output grid.\n"
        "Respond with ONLY a strict JSON 2D array of integers (e.g. `[[0,1],[2,3]]`)."
    )
    return dict(kind="json", prompt=prompt, gold=test_out, images=[data_url], requires_vision=True)


@_reg("extreme", "vision_arc_compose", "multimodal", "multimodal")
def vision_arc_compose(r, b, d):
    if b == 0:
        return _make_vis_arc_case(r, lambda g: _vis_quad_xor_transform(g, True, True), _samp_quad9, "4-QUADRANT RULE: FIND 4X4", require_examples=_req_vis_quad)
    return _make_vis_arc_case(r, lambda g: _vis_asym_crop(g, True), _samp_asym8, "FIND ASYMMETRIC OBJECT", require_examples=_req_vis_asym(True))


@_reg("extreme_cal", "cal_vision_arc_compose", "multimodal", "multimodal")
def cal_vision_arc_compose(r, b, d):
    if b == 0:
        return _make_vis_arc_case(r, lambda g: _vis_quad_xor_transform(g, False, True, cal_mode=True), _samp_quad9, "CAL 4-QUAD RULE: FIND 4X4", require_examples=_req_vis_quad)
    return _make_vis_arc_case(r, lambda g: _vis_asym_crop(g, False), _samp_asym8, "CAL ASYMMETRIC OBJECT", require_examples=_req_vis_asym(False))


# =====================================================================
# 3. LiveOIBench-Style Frontier DSU Rollback: GF(2) XOR Basis & Dynamic MSF
# =====================================================================

def _ref_dyn_xor_walk(n, ops, want_max=False):
    """Offline dynamic multiset-edge graph with weights 0 <= w < 2^20.
    Uses segment-tree-over-time + rollback DSU with root potentials + rollback GF(2) linear basis per component.
    For ['query', u, v]: returns -1 if disconnected, else min (or max if want_max) XOR over ANY walk u -> v.
    """
    BITS = 20
    q = len(ops)
    if q == 0:
        return []
    active = {}
    events = []
    queries = [None] * q
    has_q = False
    for t, op in enumerate(ops):
        kind = op[0]
        if kind == "add":
            u, v, w = op[1], op[2], op[3]
            if u > v:
                u, v = v, u
            active.setdefault((u, v, w), []).append(t)
        elif kind == "del":
            u, v, w = op[1], op[2], op[3]
            if u > v:
                u, v = v, u
            st = active[(u, v, w)].pop()
            if st <= t - 1:
                events.append((st, t - 1, u, v, w))
        else:
            queries[t] = (op[1], op[2])
            has_q = True
    for (u, v, w), starts in active.items():
        for st in starts:
            events.append((st, q - 1, u, v, w))
    if not has_q:
        return []

    size = 1
    while size < q:
        size <<= 1
    seg = [[] for _ in range(2 * size)]
    for l, r_end, u, v, w in events:
        li, ri = l + size, r_end + size
        rec = (u, v, w)
        while li <= ri:
            if li & 1:
                seg[li].append(rec)
                li += 1
            if not (ri & 1):
                seg[ri].append(rec)
                ri -= 1
            li >>= 1
            ri >>= 1

    parent = list(range(n))
    sz = [1] * n
    xor_to_par = [0] * n
    bases = [[0] * BITS for _ in range(n)]
    hist = []
    ans = [None] * q

    def find(x):
        xv = 0
        while parent[x] != x:
            xv ^= xor_to_par[x]
            x = parent[x]
        return x, xv

    def insert_basis(root, x):
        b = bases[root]
        for bit in range(BITS - 1, -1, -1):
            if (x >> bit) & 1:
                if b[bit] == 0:
                    b[bit] = x
                    hist.append((1, root, bit))
                    return
                x ^= b[bit]

    stack = [(1, 0, size - 1, False, 0)]
    while stack:
        node, l, r_end, is_exit, mark = stack.pop()
        if is_exit:
            while len(hist) > mark:
                rec = hist.pop()
                if rec[0] == 0:
                    _, x, y, old_sy, old_xp = rec
                    parent[x] = x
                    sz[y] = old_sy
                    xor_to_par[x] = old_xp
                else:
                    _, root, bit = rec
                    bases[root][bit] = 0
            continue
        if l >= q:
            continue
        mark = len(hist)
        for u, v, w in seg[node]:
            ru, xu = find(u)
            rv, xv = find(v)
            if ru == rv:
                insert_basis(ru, xu ^ xv ^ w)
            else:
                if sz[ru] > sz[rv]:
                    ru, rv = rv, ru
                    xu, xv = xv, xu
                hist.append((0, ru, rv, sz[rv], xor_to_par[ru]))
                parent[ru] = rv
                sz[rv] += sz[ru]
                xor_to_par[ru] = xu ^ xv ^ w
                # Merge ru's basis into rv's basis
                for val in bases[ru]:
                    if val:
                        insert_basis(rv, val)
        stack.append((node, l, r_end, True, mark))
        if l == r_end:
            if queries[l] is not None:
                u, v = queries[l]
                ru, xu = find(u)
                rv, xv = find(v)
                if ru != rv:
                    ans[l] = -1
                else:
                    res = xu ^ xv
                    b = bases[ru]
                    if want_max:
                        for bit in range(BITS - 1, -1, -1):
                            if b[bit] and (res ^ b[bit]) > res:
                                res ^= b[bit]
                    else:
                        for bit in range(BITS - 1, -1, -1):
                            if b[bit] and (res ^ b[bit]) < res:
                                res ^= b[bit]
                    ans[l] = res
        else:
            mid = (l + r_end) >> 1
            stack.append((node * 2 + 1, mid + 1, r_end, False, 0))
            stack.append((node * 2, l, mid, False, 0))
    return [x for x in ans if x is not None]


def _ref_dyn_msf(n, ops):
    """Offline dynamic Minimum Spanning Forest using Link-Cut / offline DC on time (simple exact weighted edge set via divide & conquer + contraction/reduction!).

    Returns list of [msf_weight, msf_edges] for each ['query'].
    Exact implementation: standard OI 'City' reduction (offline divide & conquer on edge intervals:
    reduction removes must-not-use edges, contraction locks must-use edges, shrinking graph to O(interval_len)!).
    """
    q = len(ops)
    if q == 0:
        return []
    # Collect all edge lifetimes and query timestamps
    queries_at = []
    op_to_q = [-1] * q
    active = {}
    edge_recs = []  # [l, r, u, v, w]
    for t, op in enumerate(ops):
        kind = op[0]
        if kind == "add":
            u, v, w = op[1], op[2], op[3]
            if u == v:
                continue
            if u > v:
                u, v = v, u
            active.setdefault((u, v, w), []).append(len(queries_at))
        elif kind == "del":
            u, v, w = op[1], op[2], op[3]
            if u == v:
                continue
            if u > v:
                u, v = v, u
            st = active[(u, v, w)].pop()
            if st < len(queries_at):
                edge_recs.append((st, len(queries_at) - 1, u, v, w))
        else:
            op_to_q[t] = len(queries_at)
            queries_at.append(t)
    nq = len(queries_at)
    if nq == 0:
        return []
    for (u, v, w), starts in active.items():
        for st in starts:
            if st < nq:
                edge_recs.append((st, nq - 1, u, v, w))

    ans = [None] * nq

    def find(p, x):
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            nx = p[x]
            p[x] = r
            x = nx
        return r

    def union(p, sz, a, b):
        ra, rb = find(p, a), find(p, b)
        if ra == rb:
            return False
        if sz[ra] < sz[rb]:
            ra, rb = rb, ra
        p[rb] = ra
        sz[ra] += sz[rb]
        return True

    def solve(l, r, edges, fixed_w, fixed_cnt, num_v):
        # edges: list of (el, er, u, v, w) overlapping [l, r]
        # Separate edges fully covering [l, r] vs partially covering [l, r]
        full = []
        part = []
        for e in edges:
            el, er, u, v, w = e
            if el <= l and er >= r:
                full.append(e)
            elif el <= r and er >= l:
                part.append(e)

        if l == r:
            cand = sorted(full + part, key=lambda e: e[4])
            p = list(range(num_v))
            sz = [1] * num_v
            tw, tc = fixed_w, fixed_cnt
            for _, _, u, v, w in cand:
                if union(p, sz, u, v):
                    tw += w
                    tc += 1
            ans[l] = [tw, tc]
            return

        # 1. Reduction: sort full edges; drop any edge that forms a cycle even WITHOUT partial edges!
        full.sort(key=lambda e: e[4])
        p = list(range(num_v))
        sz = [1] * num_v
        kept_full = []
        for e in full:
            if union(p, sz, e[2], e[3]):
                kept_full.append(e)

        # 2. Contraction: union ALL partial edges first; any kept_full edge still connecting two comps MUST be in MSF!
        p2 = list(range(num_v))
        sz2 = [1] * num_v
        for _, _, u, v, _ in part:
            union(p2, sz2, u, v)
        must = []
        rem_full = []
        new_w, new_c = fixed_w, fixed_cnt
        for e in kept_full:
            if union(p2, sz2, e[2], e[3]):
                must.append(e)
                new_w += e[4]
                new_c += 1
            else:
                rem_full.append(e)

        # Contract `must` edges and relabel active vertices
        p3 = list(range(num_v))
        sz3 = [1] * num_v
        for _, _, u, v, _ in must:
            union(p3, sz3, u, v)
        remap = {}
        new_edges = []
        for el, er, u, v, w in rem_full + part:
            ru, rv = find(p3, u), find(p3, v)
            if ru == rv:
                continue
            if ru not in remap:
                remap[ru] = len(remap)
            if rv not in remap:
                remap[rv] = len(remap)
            new_edges.append((el, er, remap[ru], remap[rv], w))
        nv = len(remap)
        mid = (l + r) >> 1
        solve(l, mid, new_edges, new_w, new_c, nv)
        solve(mid + 1, r, new_edges, new_w, new_c, nv)

    solve(0, nq - 1, edge_recs, 0, 0, n)
    return ans


def _gen_weighted_dsu_ops(rng, n, q, mode, max_w):
    ops = []
    live = []
    for _ in range(min(n, q // 4)):
        u = rng.randrange(n)
        v = rng.randrange(n)
        if mode == "msf" and u == v:
            v = (v + 1) % n
        w = rng.randrange(1, max_w)
        ops.append(["add", u, v, w])
        live.append((u, v, w))
    while len(ops) < q:
        roll = rng.random()
        if roll < 0.38 or not live:
            if live and rng.random() < 0.14:
                u, v, w = rng.choice(live)
            else:
                u = rng.randrange(n)
                v = rng.randrange(n)
                if mode == "msf" and u == v:
                    v = (v + 1) % n
                w = rng.randrange(1, max_w)
            ops.append(["add", u, v, w])
            live.append((u, v, w))
        elif roll < 0.68:
            u, v, w = live.pop(rng.randrange(len(live)))
            ops.append(["del", u, v, w])
        else:
            if mode == "msf":
                ops.append(["query"])
            else:
                ops.append(["query", rng.randrange(n), rng.randrange(n)])
    return ops


@_reg("extreme", "oi_dsu_rollback", "python_backend", "coding_exec")
def oi_dsu_rollback(r, b, d):
    if b == 0:
        tests = []
        for n, q in ((6, 22), (10, 36), (4000, 10000)):
            ops = _gen_weighted_dsu_ops(r, n, q, "xor", 1 << 20)
            tests.append({"args": [n, ops], "expected": _ref_dyn_xor_walk(n, ops, want_max=False)})
        prompt = (
            "Write a Python function `solve_dyn_min_xor_walk(n, ops)` (pure stdlib only).\n"
            "Vertices are `0..n-1`. Undirected edges have non-negative integer weights `0 <= w < 2**20` "
            "(**multiset** semantics on `(min(u,v), max(u,v), w)`; self-loops allowed and can reduce XOR via cycles!).\n"
            "Process `ops` in order:\n"
            "- `['add', u, v, w]`: add one copy of edge `(u, v)` with weight `w`.\n"
            "- `['del', u, v, w]`: remove one copy of currently present `(u, v, w)`.\n"
            "- `['query', u, v]`: append `-1` if `u` and `v` are disconnected, else the **MINIMUM possible bitwise XOR** "
            "of edge weights over ANY walk (not necessarily simple!) from `u` to `v`.\n"
            "Must handle `n=4000, len(ops)=10000` well under 3 seconds. Return ONLY the Python code."
        )
        return dict(kind="code_exec", prompt=prompt, gold=None,
                    spec={"func": "solve_dyn_min_xor_walk", "tests": tests})
    tests = []
    for n, q in ((6, 22), (10, 36), (4000, 10000)):
        ops = _gen_weighted_dsu_ops(r, n, q, "msf", 500)
        tests.append({"args": [n, ops], "expected": _ref_dyn_msf(n, ops)})
    prompt = (
        "Write a Python function `solve_dyn_msf(n, ops)` (pure stdlib only).\n"
        "Vertices are `0..n-1`. Undirected weighted edges use **multiset** semantics on `(min(u,v), max(u,v), w)`.\n"
        "Process `ops` in order:\n"
        "- `['add', u, v, w]`: add one copy of edge `(u, v)` with positive weight `w`.\n"
        "- `['del', u, v, w]`: remove one copy of currently present `(u, v, w)`.\n"
        "- `['query']`: append `[total_weight, edge_count]` of a **Minimum Spanning Forest** of the current graph.\n"
        "Must handle `n=4000, len(ops)=10000` well under 3 seconds. Return ONLY the Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=None,
                spec={"func": "solve_dyn_msf", "tests": tests})


@_reg("extreme_cal", "cal_oi_dsu_rollback", "python_backend", "coding_exec")
def cal_oi_dsu_rollback(r, b, d):
    if b == 0:
        tests = []
        for n, q in ((6, 22), (10, 36), (4000, 10000)):
            ops = _gen_weighted_dsu_ops(r, n, q, "xor", 1 << 20)
            tests.append({"args": [n, ops], "expected": _ref_dyn_xor_walk(n, ops, want_max=True)})
        prompt = (
            "Write a Python function `solve_dyn_max_xor_walk(n, ops)` (pure stdlib only).\n"
            "Vertices are `0..n-1`. Undirected edges have weights `0 <= w < 2**20` (**multiset** semantics on `(min(u,v), max(u,v), w)`; self-loops allowed).\n"
            "Process `ops` in order:\n"
            "- `['add', u, v, w]`, `['del', u, v, w]`, `['query', u, v]`.\n"
            "For each query append `-1` if disconnected, else the **MAXIMUM possible bitwise XOR** over ANY walk from `u` to `v`.\n"
            "Must handle `n=4000, len(ops)=10000` well under 3 seconds. Return ONLY the Python code."
        )
        return dict(kind="code_exec", prompt=prompt, gold=None,
                    spec={"func": "solve_dyn_max_xor_walk", "tests": tests})
    tests = []
    for n, q in ((6, 22), (10, 36), (4000, 10000)):
        ops = _gen_weighted_dsu_ops(r, n, q, "msf", 500)
        tests.append({"args": [n, ops], "expected": _ref_dyn_msf(n, ops)})
    prompt = (
        "Write a Python function `solve_dyn_msf_cal(n, ops)` (pure stdlib only).\n"
        "Maintain a dynamic undirected weighted graph (multiset `(min(u,v), max(u,v), w)`) over vertices `0..n-1`.\n"
        "On each `['query']`, append `[msf_weight, msf_edge_count]` for the current graph's Minimum Spanning Forest.\n"
        "Must handle `n=4000, len(ops)=10000` well under 3 seconds. Return ONLY the Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=None,
                spec={"func": "solve_dyn_msf_cal", "tests": tests})


# =====================================================================
# 4. LiveOIBench-Style Frontier Dynamic Trees & Path k-th w/ Updates
# =====================================================================

class _LCTAffine:
    """Iterative-safe Link-Cut Tree maintaining non-commutative affine functions on directed paths u -> v."""
    __slots__ = ("n", "mod", "ch0", "ch1", "par", "rev", "va", "vb", "fa", "fb", "ra", "rb")

    def __init__(self, n, funcs, mod):
        self.n = n
        self.mod = mod
        self.ch0 = [-1] * n
        self.ch1 = [-1] * n
        self.par = [-1] * n
        self.rev = [False] * n
        self.va = [f[0] % mod for f in funcs]
        self.vb = [f[1] % mod for f in funcs]
        self.fa = list(self.va)
        self.fb = list(self.vb)
        self.ra = list(self.va)
        self.rb = list(self.vb)

    def _is_root(self, x):
        p = self.par[x]
        return p == -1 or (self.ch0[p] != x and self.ch1[p] != x)

    def _pull(self, x):
        mod = self.mod
        # Forward: left -> x -> right (i.e. right(x(left(y))))
        a, b = self.va[x], self.vb[x]
        ra, rb = a, b
        l = self.ch0[x]
        if l != -1:
            # fwd: x(left)
            b = (a * self.fb[l] + b) % mod
            a = (a * self.fa[l]) % mod
        r = self.ch1[x]
        if r != -1:
            # fwd: right(x(left))
            b = (self.fa[r] * b + self.fb[r]) % mod
            a = (self.fa[r] * a) % mod
        # Reverse: right -> x -> left (i.e. left(x(right(y))))
        if r != -1:
            rb = (ra * self.rb[r] + rb) % mod
            ra = (ra * self.ra[r]) % mod
        if l != -1:
            rb = (self.ra[l] * rb + self.rb[l]) % mod
            ra = (self.ra[l] * ra) % mod
        self.fa[x], self.fb[x] = a, b
        self.ra[x], self.rb[x] = ra, rb

    def _apply_rev(self, x):
        if x != -1:
            self.rev[x] = not self.rev[x]
            self.ch0[x], self.ch1[x] = self.ch1[x], self.ch0[x]
            self.fa[x], self.ra[x] = self.ra[x], self.fa[x]
            self.fb[x], self.rb[x] = self.rb[x], self.fb[x]

    def _push(self, x):
        if self.rev[x]:
            self.rev[x] = False
            self._apply_rev(self.ch0[x])
            self._apply_rev(self.ch1[x])

    def _push_down_child(self, x):
        if self.rev[x]:
            self._push(x)

    def _rotate(self, x):
        p = self.par[x]
        g = self.par[p]
        is_right = (self.ch1[p] == x)
        b = self.ch0[x] if is_right else self.ch1[x]
        if not self._is_root(p):
            if self.ch0[g] == p:
                self.ch0[g] = x
            else:
                self.ch1[g] = x
        self.par[x] = g
        if is_right:
            self.ch1[p] = b
            self.ch0[x] = p
        else:
            self.ch0[p] = b
            self.ch1[x] = p
        if b != -1:
            self.par[b] = p
        self.par[p] = x
        self._pull(p)
        self._pull(x)

    def _splay(self, x):
        stk = [x]
        y = x
        while not self._is_root(y):
            y = self.par[y]
            stk.append(y)
        for node in reversed(stk):
            self._push(node)
        while not self._is_root(x):
            p = self.par[x]
            if not self._is_root(p):
                g = self.par[p]
                if (self.ch0[p] == x) == (self.ch0[g] == p):
                    self._rotate(p)
                else:
                    self._rotate(x)
            self._rotate(x)

    def access(self, x):
        last = -1
        y = x
        while y != -1:
            self._splay(y)
            self.ch1[y] = last
            self._pull(y)
            last = y
            y = self.par[y]
        self._splay(x)
        return last

    def make_root(self, x):
        self.access(x)
        self._apply_rev(x)

    def find_root(self, x):
        self.access(x)
        while True:
            self._push(x)
            if self.ch0[x] == -1:
                break
            x = self.ch0[x]
        self._splay(x)
        return x

    def connected(self, u, v):
        if u == v:
            return True
        self.make_root(u)
        return self.find_root(v) == u

    def link(self, u, v):
        self.make_root(u)
        if self.find_root(v) != u:
            self.par[u] = v

    def cut(self, u, v):
        self.make_root(u)
        if self.find_root(v) == u and self.par[v] == u and self.ch0[v] == -1:
            self.par[v] = -1
            self.ch1[u] = -1
            self._pull(u)

    def set_val(self, x, a, b):
        self.access(x)
        self.va[x] = a % self.mod
        self.vb[x] = b % self.mod
        self._pull(x)

    def eval_path(self, u, v, x):
        if u == v:
            return (self.va[u] * (x % self.mod) + self.vb[u]) % self.mod
        self.make_root(u)
        if self.find_root(v) != u:
            return -1
        # After find_root(v), access(v) was called, so v is splayed with path u -> ... -> v in its tree
        # Ensure we read freshly pulled values on v after pushing rev flags
        self._splay(v)
        return (self.fa[v] * (x % self.mod) + self.fb[v]) % self.mod


def _ref_lct_affine(n, edges, funcs, ops, mod):
    lct = _LCTAffine(n, funcs, mod)
    for u, v in edges:
        lct.link(u, v)
    out = []
    for op in ops:
        k = op[0]
        if k == "link":
            lct.link(op[1], op[2])
        elif k == "cut":
            lct.cut(op[1], op[2])
        elif k == "set":
            lct.set_val(op[1], op[2], op[3])
        else:
            out.append(lct.eval_path(op[1], op[2], op[3]))
    return out


def _ref_tree_path_kth(n, edges, vals, ops):
    """Exact tree path k-th smallest (1-indexed) with point updates via HLD + compressed Fenwick-of-Fenwicks?
    Fast exact reference: HLD + Mo/CDQ or offline square-root decomposition over value-blocks per Euler/HLD?
    Even cleaner & guaranteed < 0.08s for n=1200, q=1500: binary search on sorted values? No, just HLD segments +
    coordinate-compressed Fenwick tree of sorted-bucket counts (or direct sorted-slice on small chains with bisect!).
    Wait: for n=1200, q=1500, exact CDQ divide & conquer on time OR simple HLD + bisect over 100k? Let's write clean
    offline Parallel Binary Search with HLD+BIT — pure O((n+q) log^2 n) and < 0.06s!
    """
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
        while u != -1:
            head[u] = h
            pos[u] = cur
            cur += 1
            hv = heavy[u]
            for v in adj[u]:
                if v != parent[u] and v != hv:
                    stk.append((v, v))
            u = hv

    # Build event stream: (val, sign, pos_or_u, v, k, qid)
    events = []
    cur_vals = list(vals)
    for i, x in enumerate(vals):
        events.append((0, x, 1, pos[i], 0, -1))
    n_q = 0
    for op in ops:
        if op[0] == "set":
            v, nv = op[1], op[2]
            events.append((0, cur_vals[v], -1, pos[v], 0, -1))
            cur_vals[v] = nv
            events.append((0, nv, 1, pos[v], 0, -1))
        else:
            events.append((1, op[1], op[2], op[3], 0, n_q))
            n_q += 1
    if n_q == 0:
        return []

    uniq = sorted({e[1] for e in events if e[0] == 0})
    ans = [0] * n_q
    bit = [0] * (n + 1)

    def b_add(i, d):
        i += 1
        while i <= n:
            bit[i] += d
            i += i & -i

    def b_sum(i):
        i += 1
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    def path_cnt(u, v):
        tot = 0
        while head[u] != head[v]:
            if depth[head[u]] < depth[head[v]]:
                u, v = v, u
            tot += b_sum(pos[u]) - (b_sum(pos[head[u]] - 1) if pos[head[u]] > 0 else 0)
            u = parent[head[u]]
        if depth[u] > depth[v]:
            u, v = v, u
        tot += b_sum(pos[v]) - (b_sum(pos[u] - 1) if pos[u] > 0 else 0)
        return tot

    # Parallel Binary Search (overall divide & conquer over value space)
    stk_pbs = [(0, len(uniq) - 1, events)]
    while stk_pbs:
        lo, hi, evs = stk_pbs.pop()
        if not evs:
            continue
        if lo == hi:
            val = uniq[lo]
            for e in evs:
                if e[0] == 1:
                    ans[e[5]] = val
            continue
        mid = (lo + hi) >> 1
        mv = uniq[mid]
        left = []
        right = []
        touched = []
        for e in evs:
            if e[0] == 0:
                if e[1] <= mv:
                    b_add(e[3], e[2])
                    touched.append((e[3], -e[2]))
                    left.append(e)
                else:
                    right.append(e)
            else:
                cnt = path_cnt(e[1], e[2])
                if e[3] <= cnt:
                    left.append(e)
                else:
                    right.append((1, e[1], e[2], e[3] - cnt, 0, e[5]))
        for idx, d in touched:
            b_add(idx, d)
        stk_pbs.append((mid + 1, hi, right))
        stk_pbs.append((lo, mid, left))
    return ans


def _gen_lct_ops(rng, n, q, mod):
    edges = []
    live = []
    for i in range(1, n):
        if rng.random() < 0.7:
            p = rng.randrange(0, i)
            edges.append([p, i])
            live.append((p, i))
    funcs = [[rng.randrange(1, 50), rng.randrange(0, 50)] for _ in range(n)]
    ops = []
    for _ in range(q):
        roll = rng.random()
        if roll < 0.22 and live:
            idx = rng.randrange(len(live))
            u, v = live.pop(idx)
            ops.append(["cut", u, v])
        elif roll < 0.42:
            # Try adding an edge between two distinct vertices (might be no-op if already connected)
            u = rng.randrange(n)
            v = rng.randrange(n)
            if u != v:
                ops.append(["link", u, v])
                live.append((u, v))
            else:
                ops.append(["set", u, rng.randrange(1, 50), rng.randrange(0, 50)])
        elif roll < 0.62:
            ops.append(["set", rng.randrange(n), rng.randrange(1, 50), rng.randrange(0, 50)])
        else:
            ops.append(["eval", rng.randrange(n), rng.randrange(n), rng.randrange(0, 50)])
    return edges, funcs, ops


def _gen_kth_case(rng, n, q):
    edges = []
    # For large stress tests build a chain so naive O(n*q) path traversal times out (>3s)
    for i in range(1, n):
        if n >= 200:
            edges.append([i - 1, i])
        else:
            lo = max(0, i - 5) if rng.random() < 0.35 else 0
            edges.append([rng.randrange(lo, i), i])
    # Compute path lengths quickly via parent/depth
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    par = [-1] * n; dep = [0] * n; ord_ = [0]
    for u in ord_:
        for v in adj[u]:
            if v != par[u]:
                par[v] = u; dep[v] = dep[u] + 1; ord_.append(v)
    def plen(u, v):
        if n >= 200:
            return abs(v - u) + 1
        d = 1
        while u != v:
            if dep[u] >= dep[v]: u = par[u]
            else: v = par[v]
            d += 1
        return d
    hi_v = 10000 if n >= 200 else 200
    vals = [rng.randrange(-hi_v, hi_v + 1) for _ in range(n)]
    ops = []
    for _ in range(q):
        if rng.random() < 0.2:
            ops.append(["set", rng.randrange(n), rng.randrange(-hi_v, hi_v + 1)])
        else:
            if n >= 200:
                u = rng.randrange(0, n // 4)
                v = rng.randrange((3 * n) // 4, n)
            else:
                u, v = rng.randrange(n), rng.randrange(n)
            L = plen(u, v)
            ops.append(["kth", u, v, rng.randrange(1, L + 1)])
    return edges, vals, ops


@_reg("extreme", "oi_tree_hld", "python_backend", "coding_exec")
def oi_tree_hld(r, b, d):
    if b == 0:
        mod = 998244353
        tests = []
        for n, q in ((7, 22), (14, 40), (1500, 2500)):
            edges, funcs, ops = _gen_lct_ops(r, n, q, mod)
            tests.append({"args": [n, edges, funcs, ops, mod],
                          "expected": _ref_lct_affine(n, edges, funcs, ops, mod)})
        prompt = (
            "Write a Python function `solve_dynamic_tree_affine(n, edges, funcs, ops, mod)` (pure stdlib only).\n"
            "Maintain a **dynamic forest** on vertices `0..n-1` initialized with `edges`. "
            "Each vertex `v` holds an affine function `f_v(x) = (funcs[v][0] * x + funcs[v][1]) % mod` (NOT commutative!).\n"
            "Process `ops` in order:\n"
            "- `['link', u, v]`: add undirected edge `(u, v)` IF `u` and `v` are currently in different components (else ignore).\n"
            "- `['cut', u, v]`: remove undirected edge `(u, v)` IF it currently exists (else ignore).\n"
            "- `['set', v, a, b]`: set `f_v(x) = (a * x + b) % mod`.\n"
            "- `['eval', u, v, x]`: append `-1` if `u` and `v` are disconnected, else apply `f_p` sequentially along the unique path `p_0=u, ..., p_k=v` starting at `x % mod`.\n"
            "Must handle `n=1500, len(ops)=2500` well under 3s. Return ONLY the Python code."
        )
        return dict(kind="code_exec", prompt=prompt, gold=None,
                    spec={"func": "solve_dynamic_tree_affine", "tests": tests})
    tests = []
    for n, q in ((7, 18), (14, 30), (6000, 10000)):
        edges, vals, ops = _gen_kth_case(r, n, q)
        tests.append({"args": [n, edges, vals, ops],
                      "expected": _ref_tree_path_kth(n, edges, vals, ops)})
    prompt = (
        "Write a Python function `solve_tree_path_kth(n, edges, vals, ops)` (pure stdlib only).\n"
        "You are given a tree on `0..n-1` (`edges`) with initial integer values `vals`.\n"
        "Process `ops` in order:\n"
        "- `['set', v, new_val]`: update vertex `v`'s value to `new_val`.\n"
        "- `['kth', u, v, k]`: append the **1-indexed k-th smallest** value among all vertices on the unique path between `u` and `v` (inclusive).\n"
        "Must handle `n=6000, len(ops)=10000` well under 3s. Return ONLY the Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=None,
                spec={"func": "solve_tree_path_kth", "tests": tests})


@_reg("extreme_cal", "cal_oi_tree_hld", "python_backend", "coding_exec")
def cal_oi_tree_hld(r, b, d):
    if b == 0:
        mod = 1000000007
        tests = []
        for n, q in ((7, 22), (14, 40), (1500, 2500)):
            edges, funcs, ops = _gen_lct_ops(r, n, q, mod)
            tests.append({"args": [n, edges, funcs, ops, mod],
                          "expected": _ref_lct_affine(n, edges, funcs, ops, mod)})
        prompt = (
            "Write a Python function `solve_dyn_forest_affine(n, edges, funcs, ops, mod)` (pure stdlib only).\n"
            "Maintain a dynamic forest on `0..n-1` where `funcs[v] = [a, b]` defines `f_v(x) = (a * x + b) % mod`:\n"
            "- `['link', u, v]`: add undirected edge `(u, v)` (no-op if `u` and `v` are already connected).\n"
            "- `['cut', u, v]`: remove undirected edge `(u, v)` (no-op if not present).\n"
            "- `['set', v, a, b]`: set `funcs[v] = [a, b]`.\n"
            "- `['eval', u, v, x]`: compose node functions along the unique path `p_0=u, p_1, ..., p_k=v` in order `u -> v` "
            "(i.e., `f_{p_k}(...f_{p_1}(f_{p_0}(x))...) % mod`), appending `-1` if `u` and `v` are disconnected.\n"
            "Must handle `n=1500, len(ops)=2500` well under 3s. Return ONLY the Python code."
        )
        return dict(kind="code_exec", prompt=prompt, gold=None,
                    spec={"func": "solve_dyn_forest_affine", "tests": tests})
    tests = []
    for n, q in ((7, 18), (14, 30), (6000, 10000)):
        edges, vals, ops = _gen_kth_case(r, n, q)
        tests.append({"args": [n, edges, vals, ops],
                      "expected": _ref_tree_path_kth(n, edges, vals, ops)})
    prompt = (
        "Write a Python function `solve_tree_kth_updates(n, edges, vals, ops)` (pure stdlib only).\n"
        "On a tree (`0..n-1`, `edges`, `vals`), process `['set', v, new_val]` and `['kth', u, v, k]` "
        "(1-indexed k-th smallest on path `u..v` inclusive). Must handle `n=6000, len(ops)=10000` well under 3s.\n"
        "Return ONLY the Python code."
    )
    return dict(kind="code_exec", prompt=prompt, gold=None,
                spec={"func": "solve_tree_kth_updates", "tests": tests})


# =====================================================================
# 5. NoLiMa-Style Hardened Multi-Hop w/ Decoys & Late Revisions (~150k chars)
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
    ("harbor_outage_min", "longest disruption at a Nordic maritime gateway",
     "Oslo fjord dockyard link went dark for {v} minutes before backup microwave routing restored telemetry.",
     "Bergen coastal pier performed a scheduled {d}-minute maintenance test (not an unexpected drop).",
     "Follow-up memo on the Oslo fjord dockyard event: final audit adjusted that downtime by {rev:+d} minutes.", (45, 97)),
    ("chiller_cost_k", "financial damage caused by a midnight refrigeration excursion",
     "At 01:14 in Sub-Basement B, a glycol valve stuck open; resulting spoilage totaled ${v},000 in write-offs.",
     "Daytime preventive inspection in Sub-Basement A budgeted ${d},000 for spare seals (zero loss incurred).",
     "Accounting update for Sub-Basement B's 01:14 glycol incident: salvage credit reduced write-offs by {neg_rev} thousand.", (160, 488)),
    ("aerial_alt_ft", "peak altitude reached during the alpine glider sortie",
     "Pilot H. Lindstrom logged a thermic climb to {v} feet above the Matterhorn ridge line.",
     "Pre-flight simulator rehearsal pegged the synthetic ceiling at {d} feet (never flown).",
     None, (11200, 16900)),
    ("kiln_temp_c", "operating heat setting for the porcelain firing cycle",
     "Master potter Sato held the stoneware chamber steady at {v} C through the glaze vitrification soak.",
     "Drying rack thermostat rested at {d} C overnight before loading the stoneware pieces.",
     "Correction from Sato's studio notebook: thermocouple calibration showed the true soak was {rev:+d} C.", (1190, 1340)),
    ("vineyard_ha", "hectares planted across the Iberian coastal estate",
     "Agronomists surveyed {v} ha of terraced Albarino vines along the Galician hillside.",
     "Surrounding pine windbreak covered {d} ha adjacent to the Galician ridge (unplanted forest).",
     None, (41, 189)),
    ("bridge_span_m", "horizontal gap cleared by the timber footbridge",
     "Surveyors stretched the laminated-spruce walkway across a {v} meter ravine above the creek.",
     "Earlier concrete culvert downstream spanned {d} meters across the roadside ditch.",
     None, (34, 96)),
    ("alloy_pct", "tin concentration in the bell-foundry bronze melt",
     "Metallurgist Brenner poured a casting batch containing {v}% cassiterite-derived metal into the clay mold.",
     "Crucible slag assay showed {d}% residual sand impurities before skimming.",
     None, (17, 26)),
    ("manuscript_yr", "year the monastic herbal codex was bound",
     "Curators radiocarbon-dated the calfskin vellum volume of medicinal plants to {v} CE.",
     "An unrelated wax seal inside the library drawer carried the stamp {d} CE.",
     None, (1381, 1496)),
]

_NOLIMA_CAL_SPECS = [
    ("canal_depth_cm", "minimum draft measured inside the Flemish waterway lock",
     "Bargemaster Peeters chalked {v} centimeters on the sluice sill near Bruges after spring dredging.",
     "High-water flood mark painted on the outer seawall read {d} centimeters (not the sill clearance).",
     "Hydrographic correction for Peeters' Bruges sluice reading: final verified depth adjusted by {rev:+d} cm.", (195, 340)),
    ("observatory_mm", "aperture diameter of the Atacama optical instrument",
     "Astrophysicist Mendez collimated the primary parabolic glass mirror at {v} millimeters width.",
     "Finder scope eyepiece housing measured {d} millimeters across the rim.",
     None, (620, 980)),
    ("locomotive_psi", "boiler pressure sustained on the steep mountain grade",
     "Fireman Novak watched the brass gauge steady at {v} pounds per square inch climbing the pass.",
     "Air-brake reservoir needle held at {d} pounds per square inch while idling in the yard.",
     "Engineer log addendum on Novak's mountain pass climb: calibrated gauge read {rev:+d} psi vs raw needle.", (195, 275)),
    ("granary_tons", "grain tonnage stowed inside the Prairie concrete silo",
     "Inspector Halvorsen stamped the manifest for {v} metric tonnes of winter durum harvest.",
     "Adjacent empty bin was rated for {d} metric tonnes nominal capacity (currently vacant).",
     None, (420, 890)),
    ("cello_hz", "reference concert pitch adopted by the Baroque ensemble",
     "Harpsichordist Duval tuned the gut strings to A={v} cycles per second before rehearsal.",
     "Doorbell chime inside the green room resonated at {d} cycles per second.",
     "Stage manager note for Duval's tuning session: final concert pitch shifted by {rev:+d} Hz.", (415, 442)),
    ("quarry_depth_m", "vertical drop from rim to floor of the marble pit",
     "Geologist Conti measured {v} meters straight down to the flooded Carrara bench.",
     "Access ramp coiled {d} meters horizontally along the outer rim perimeter.",
     None, (58, 142)),
    ("bakery_batch", "loaves removed from the brick hearth before dawn",
     "Apprentice Klein stacked {v} sourdough boules onto cooling racks by 05:30.",
     "Dry flour inventory listed {d} unopened burlap sacks in the storeroom.",
     None, (130, 390)),
    ("tidal_range_dm", "vertical swing between high and low water in the estuary",
     "Hydrographer Moreau recorded a {v}-decimeter shift along the Brittany quay marker.",
     "Freshwater weir upstream maintained a steady {d}-decimeter pool height.",
     None, (48, 118)),
]


def _build_nolima_case(r, b, specs, target_chars=165_000):
    gold = {}
    events = []  # (frac_pos, text)
    n_sp = len(specs)
    net_delta = 0
    rev_idx = 0
    for si, (key, clue, tpl, decoy_tpl, rev_tpl, (lo, hi)) in enumerate(specs):
        base = r.randrange(lo, hi + 1)
        if b == 1 and base % 2 == 0:
            base += 1 if base < hi else -1
        decoy = base + r.choice((-19, -11, 13, 23))
        if decoy <= 0:
            decoy = base + 17
        final = base
        base_pos = (si + 0.30) / n_sp
        events.append((max(0.02, base_pos - 0.07), decoy_tpl.format(d=decoy)))
        events.append((base_pos, tpl.format(v=base)))
        if rev_tpl is not None:
            delta = r.choice((-14, -9, 7, 12))
            if "{neg_rev}" in rev_tpl:
                neg_rev = abs(delta) if delta < 0 else r.choice((7, 11, 14, 18))
                eff1 = -neg_rev
                events.append((min(0.92, base_pos + 0.16), rev_tpl.format(neg_rev=neg_rev)))
            else:
                eff1 = delta
                events.append((min(0.92, base_pos + 0.16), rev_tpl.format(rev=delta)))
            final += eff1
            if rev_idx == 0:
                # Retracted decoy correction (must be IGNORED — leaves eff1 intact!)
                bad_d = r.choice((-21, 17, 29))
                events.append((min(0.95, base_pos + 0.30),
                               f"DRAFT (SUPERSEDED / NOT APPROVED) addendum for the {clue}: hypothetical adjustment of {bad_d:+d} was rejected by audit."))
                net_delta += eff1
            elif rev_idx == 1:
                # Chained SECOND real correction that applies ON TOP of the first correction!
                eff2 = r.choice((-8, -5, 6, 11))
                events.append((min(0.96, base_pos + 0.34),
                               f"Second and final certified revision for the {clue}: apply an additional {eff2:+d} on top of the earlier adjustment."))
                final += eff2
                net_delta += eff1 + eff2
            else:
                # Cancel-memo that REVERSES the first adjustment completely!
                events.append((min(0.97, base_pos + 0.36),
                               f"Formal cancellation notice for the {clue}: retract the prior follow-up correction entirely and restore the original figure."))
                final = base
            rev_idx += 1
        gold[key] = final

    # Aggregate checksums so every single missed revision, retraction, or chained update fails loudly
    gold["_revised_sum"] = sum(gold[k] for k, _, _, _, rv, _ in specs if rv is not None)
    gold["_net_delta"] = net_delta

    chunks = []
    total = 0
    idx = 0
    while total < target_chars:
        line = f"[MEMO-{idx:04d}] " + r.choice(_NOLIMA_NOISE) + " " + r.choice(_NOLIMA_NOISE)
        chunks.append(line)
        total += len(line) + 1
        idx += 1
    n_chunks = len(chunks)
    used = set()
    for frac, txt in events:
        pos = max(1, min(n_chunks - 2, int(frac * n_chunks)))
        while pos in used:
            pos = (pos + 3) % (n_chunks - 2) + 1
        used.add(pos)
        chunks[pos] = f"[MEMO-{pos:04d}] " + txt
    rev_keys = [k for k, _, _, _, rv, _ in specs if rv is not None]
    q_lines = "\n".join(f'- `"{key}"`: final adjusted integer for the {clue}' for key, clue, _, _, _, _ in specs)
    q_lines += f'\n- `"_revised_sum"`: exact sum of the final values for the items that had follow-up correction memos ({", ".join(rev_keys)})'
    q_lines += '\n- `"_net_delta"`: signed sum of ALL effective applied deltas across those items (ignore DRAFT/SUPERSEDED memos; cancelled corrections contribute 0)'
    prompt = (
        f"Read the entire archive below (~{total // 1000}k chars). Eight real facts are buried using **paraphrased language** "
        "(no literal keyword matches), alongside plausible decoy entries, **delayed follow-up corrections**, "
        "**a rejected DRAFT/SUPERSEDED addendum (ignore it!)**, **a chained second revision (apply cumulatively!)**, "
        "and **a formal cancellation notice (reverts the earlier correction back to the original value!)**.\n"
        "Extract ALL final adjusted integer values and checksums as strict JSON:\n"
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
# 6. Coupled 8-Needle MRCR w/ swap / clone / revert (~140k chars)
# =====================================================================

def _build_mrcr_case(r, b, prefix, target_chars=160_000):
    names = [f"{prefix}-{i:02d}" for i in range(1, 9)]
    events = []
    seq = 100
    # 1. Initial set for all 8 entities
    for nm in names:
        seq += r.randrange(4, 15)
        events.append({"seq": seq, "op": "set", "entity": nm, "status": "active",
                       "token": f"{r.choice(('k', 'v', 'r', 'm'))}{r.randrange(1000, 9999)}"})
    # 2. Interleaved set / clone / swap / rotate3 rounds (24 active ops)
    active_seqs_for_revert = []
    for _ in range(24):
        seq += r.randrange(4, 19)
        kind = r.choice(("set", "clone", "swap", "rotate3"))
        if kind == "set":
            nm = r.choice(names)
            ev = {"seq": seq, "op": "set", "entity": nm, "status": "active",
                  "token": f"{r.choice(('k', 'v', 'r', 'm'))}{r.randrange(1000, 9999)}"}
        elif kind == "clone":
            dst, src = r.sample(names, 2)
            ev = {"seq": seq, "op": "clone", "entity": dst, "from": src, "status": "active"}
        elif kind == "swap":
            x, y = r.sample(names, 2)
            ev = {"seq": seq, "op": "swap", "entity_a": x, "entity_b": y, "status": "active"}
        else:
            x, y, z = r.sample(names, 3)
            ev = {"seq": seq, "op": "rotate3", "entities": [x, y, z], "status": "active"}
        active_seqs_for_revert.append(seq)
        events.append(ev)
        if r.random() < 0.60:
            dseq = seq + 1
            events.append({"seq": dseq, "op": "set", "entity": r.choice(names),
                           "status": r.choice(("draft", "retracted")),
                           "token": f"x{r.randrange(1000, 9999)}"})
    # 3. Revert 5 earlier active events, PLUS 1 revert-of-a-revert (re-activating the first reverted event!)
    reverted_targets = r.sample(active_seqs_for_revert[:16], 5)
    rev_seqs = []
    for tgt in sorted(reverted_targets):
        seq += r.randrange(5, 19)
        rev_seqs.append((seq, tgt))
        events.append({"seq": seq, "op": "revert", "target_seq": tgt, "status": "active"})
    # Revert-of-a-revert cancels the revert event itself -> target event IS applied!
    seq += r.randrange(5, 15)
    undo_rev_seq, reactivated_seq = rev_seqs[0]
    events.append({"seq": seq, "op": "revert", "target_seq": undo_rev_seq, "status": "active"})
    # 4. Final round of 5 updates
    for _ in range(5):
        seq += r.randrange(4, 15)
        kind = r.choice(("set", "swap", "rotate3"))
        if kind == "set":
            dst = r.choice(names)
            events.append({"seq": seq, "op": "set", "entity": dst, "status": "active",
                           "token": f"{r.choice(('k', 'v', 'r', 'm'))}{r.randrange(1000, 9999)}"})
        elif kind == "swap":
            dst, src = r.sample(names, 2)
            events.append({"seq": seq, "op": "swap", "entity_a": dst, "entity_b": src, "status": "active"})
        else:
            x, y, z = r.sample(names, 3)
            events.append({"seq": seq, "op": "rotate3", "entities": [x, y, z], "status": "active"})

    # Two-pass exact resolution of active non-reverted seqs (supports revert-of-a-revert!)
    by_seq = {ev["seq"]: ev for ev in events if ev["status"] == "active"}
    cancelled = set()
    for ev in sorted(by_seq.values(), key=lambda e: e["seq"], reverse=True):
        if ev["seq"] in cancelled:
            continue
        if ev["op"] == "revert":
            cancelled.add(ev["target_seq"])

    state = {nm: None for nm in names}
    prev_state = {nm: None for nm in names}
    active_ops = 0
    for ev in sorted(by_seq.values(), key=lambda e: e["seq"]):
        if ev["seq"] in cancelled or ev["op"] == "revert":
            continue
        op = ev["op"]
        active_ops += 1
        if op == "set":
            nm = ev["entity"]
            prev_state[nm] = state[nm]
            state[nm] = ev["token"]
        elif op == "clone":
            dst, src = ev["entity"], ev["from"]
            prev_state[dst] = state[dst]
            state[dst] = state[src]
        elif op == "swap":
            a, bb = ev["entity_a"], ev["entity_b"]
            prev_state[a], prev_state[bb] = state[a], state[bb]
            state[a], state[bb] = state[bb], state[a]
        elif op == "rotate3":
            a, bb, c = ev["entities"]
            prev_state[a], prev_state[bb], prev_state[c] = state[a], state[bb], state[c]
            state[a], state[bb], state[c] = state[c], state[a], state[bb]
    gold = dict(state)
    gold[f"{names[0]}__prev"] = prev_state[names[0]]
    gold[f"{names[3]}__prev"] = prev_state[names[3]]
    gold["__active_ops"] = active_ops
    if b == 1:
        gold[f"{names[6]}__prev"] = prev_state[names[6]]

    lines = [json.dumps(ev) for ev in events]
    lookalikes = [f"{prefix}-9{i}" for i in range(1, 7)] + [f"{prefix.replace('-', '')}-0{i}" for i in range(1, 7)]
    total = sum(len(s) + 1 for s in lines)
    while total < target_chars:
        ln = json.dumps({
            "seq": r.randrange(50, 5000), "op": r.choice(("set", "clone", "rotate3")),
            "entity": r.choice(lookalikes), "from": r.choice(lookalikes),
            "entities": r.sample(lookalikes, 3),
            "status": r.choice(("active", "draft", "retracted")),
            "token": f"n{r.randrange(1000, 9999)}",
            "msg": "Background replica sync; lookalike cohort.",
        })
        lines.append(ln)
        total += len(ln) + 1
    r.shuffle(lines)
    extra_keys = f'`"{names[0]}__prev"`, `"{names[3]}__prev"`' + (f', `"{names[6]}__prev"`' if b == 1 else "")
    prompt = (
        f"Scan this ENTIRE UNSORTED JSONL log (~{total // 1000}k chars; lines are shuffled — sort strictly by integer `seq`!).\n"
        f"Track the 8 coupled entities `{', '.join(names)}` (IGNORE lookalike IDs like `{prefix}-9x` or `{prefix.replace('-', '')}-0x`, and IGNORE `draft`/`retracted` entries).\n"
        "Replay rules:\n"
        "- Resolve `revert` entries **from highest `seq` down**: an uncancelled active `revert` cancels its `target_seq`. "
        "Note: a **revert of a revert** cancels the earlier revert, **re-activating** the original event!\n"
        "- Then replay all remaining non-cancelled active non-revert ops in ascending `seq` order:\n"
        "  - `set`: `state[entity] = token`\n"
        "  - `clone`: `state[entity] = state[from]`\n"
        "  - `swap`: atomically swap `state[entity_a]` and `state[entity_b]`\n"
        "  - `rotate3`: with `entities=[a, b, c]`, atomically set `state[a], state[b], state[c] = state[c], state[a], state[b]`\n"
        f"Return a strict JSON object with all 8 final entity tokens, PLUS {extra_keys} "
        "(the value each held immediately before its LAST non-cancelled active op touching it), "
        "AND `\"__active_ops\"` (integer count of non-cancelled active non-revert ops executed).\n"
        "Return ONLY the JSON object."
    )
    return dict(kind="json", prompt=prompt + "\n\n```jsonl\n" + "\n".join(lines) + "\n```", gold=gold)


@_reg("extreme", "mrcr_8needle_state", "agentic_planner", "agentic_tools")
def mrcr_8needle_state(r, b, d):
    return _build_mrcr_case(r, b, "svc-a")


@_reg("extreme_cal", "cal_mrcr_8needle_state", "agentic_planner", "agentic_tools")
def cal_mrcr_8needle_state(r, b, d):
    return _build_mrcr_case(r, b, "shard-k")
