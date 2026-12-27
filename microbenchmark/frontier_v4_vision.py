"""v4.0 Hard Multimodal Vision Suite (Artificial Analysis Pillar 4).

3 new multimodal families in `extreme` + 3 disjoint families in `extreme_cal` (6 families, 12 tasks):
1. `vision_arc2_hard`   / `cal_vision_arc2_hard`   (ARC-AGI-2 PNG: laser+mirrors & topological enclosure parity)
2. `vision_cad_3view`   / `cal_vision_cad_3view`   (3-view orthographic CAD PNG -> maximal 3D solid volume & surface)
3. `vision_circuit_plot`/ `cal_vision_circuit_plot`(Visual logic-gate circuit PNG & multi-series scientific plot PNG)
"""
from collections import deque

from .cases import BANK
from .vision import _Canvas, _draw_line, render_arc_puzzle_png

DEFAULT_CAP = 131072


def _reg(split, domain, route, category):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case.setdefault("category", category)
            case["tier"] = "core"
            case["cap"] = DEFAULT_CAP
            case["requires_vision"] = True
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# 1. Hard ARC-AGI-2 PNG: Laser+Mirrors (v0) & Enclosure Parity (v1)
# =====================================================================

def _laser_mirror_rule(g):
    """Input: 8x8 grid with red(2) emitter on col 0 (shoots right), blue(1)='/' mirror,
    green(3)='\\' mirror, gray(9)=absorber. Beam starts yellow(4) and cyclically shifts color
    (4 -> 5 -> 6 -> 4) on EVERY mirror reflection!"""
    h, w = len(g), len(g[0])
    out = [row[:] for row in g]
    start = next(((r, 0) for r in range(h) if g[r][0] == 2), None)
    if start is None:
        return out
    r, c = start
    dr, dc = 0, 1
    beam_cols = (4, 5, 6)
    bi = 0
    seen = set()
    for _ in range(h * w * 2):
        r += dr; c += dc
        if not (0 <= r < h and 0 <= c < w):
            break
        if (r, c, dr, dc) in seen:
            break
        seen.add((r, c, dr, dc))
        v = g[r][c]
        if v == 9:
            break
        elif v == 1:
            dr, dc = -dc, -dr
            bi = (bi + 1) % 3
        elif v == 3:
            dr, dc = dc, dr
            bi = (bi + 1) % 3
        elif v == 0:
            out[r][c] = beam_cols[bi]
    return out


def _sample_laser_grid(rng):
    """Sample an 8x8 laser-mirror grid that hits at least 2 mirrors (both '/' and '\\')."""
    for _ in range(200):
        g = [[0] * 8 for _ in range(8)]
        r0 = rng.randrange(1, 7)
        g[r0][0] = 2
        # Place 2..3 mirrors along a guaranteed bounce path + 1 absorber + 1 distractor mirror
        c1 = rng.randrange(2, 7)
        m1 = rng.choice([1, 3])
        g[r0][c1] = m1
        # After hitting m1 going right (0, 1):
        # m1==1 ('/') -> (-1, 0) up; m1==3 ('\') -> (1, 0) down
        dr1 = -1 if m1 == 1 else 1
        if dr1 == -1 and r0 >= 2:
            r2 = rng.randrange(0, r0)
        elif dr1 == 1 and r0 <= 5:
            r2 = rng.randrange(r0 + 1, 8)
        else:
            continue
        m2 = 3 if m1 == 1 else 1  # opposite mirror so BOTH '/' and '\' are exercised!
        g[r2][c1] = m2
        # Optional absorber along 3rd leg
        dr2, dc2 = (-0, -dr1) if m2 == 1 else (0, dr1)
        # Check absorber placement 2+ cells away
        ra, ca = r2 + 2 * dr2, c1 + 2 * dc2
        if 0 <= ra < 8 and 0 <= ca < 8 and g[ra][ca] == 0:
            g[ra][ca] = 9
        out = _laser_mirror_rule(g)
        has4 = any(v == 4 for row in out for v in row)
        has5 = any(v == 5 for row in out for v in row)
        has6 = any(v == 6 for row in out for v in row)
        if has4 and has5 and has6:
            return g, out
    raise RuntimeError("failed to sample laser grid")


def _enclosure_parity_rule(g):
    """Closed blue(1) walls enclose 0-regions (4-connected).
    Exterior 0-cells (reaching grid border) stay 0.
    Enclosed 0-regions with EVEN cell count become green(3); ODD cell count become purple(5)."""
    h, w = len(g), len(g[0])
    out = [row[:] for row in g]
    ext = [[False] * w for _ in range(h)]
    q = deque()
    for r in range(h):
        for c in (0, w - 1):
            if g[r][c] == 0 and not ext[r][c]:
                ext[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if g[r][c] == 0 and not ext[r][c]:
                ext[r][c] = True
                q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not ext[nr][nc] and g[nr][nc] == 0:
                ext[nr][nc] = True
                q.append((nr, nc))
    seen = [[False] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if g[r][c] == 0 and not ext[r][c] and not seen[r][c]:
                comp = []
                qq = deque([(r, c)])
                seen[r][c] = True
                while qq:
                    cr, cc = qq.popleft()
                    comp.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not ext[nr][nc] and not seen[nr][nc] and g[nr][nc] == 0:
                            seen[nr][nc] = True
                            qq.append((nr, nc))
                fill = 3 if len(comp) % 2 == 0 else 5
                for cr, cc in comp:
                    out[cr][cc] = fill
    return out


def _sample_enclosure_grid(rng):
    """Sample a 9x9 grid containing 2 disjoint closed blue(1) rectangular/L-shaped loops
    (one even-area interior and one odd-area interior) plus an open U-shape decoy."""
    for _ in range(200):
        g = [[0] * 9 for _ in range(9)]
        # Box 1 (top-left area): inner size (h1, w1) with even area (e.g. 1x2, 2x1, 2x2)
        h1, w1 = rng.choice([(1, 2), (2, 1), (2, 2)])
        r1, c1 = rng.randrange(0, 2), rng.randrange(0, 2)
        for rr in range(r1, r1 + h1 + 2):
            for cc in range(c1, c1 + w1 + 2):
                if rr in (r1, r1 + h1 + 1) or cc in (c1, c1 + w1 + 1):
                    g[rr][cc] = 1
        # Box 2 (bottom-right area): inner size (h2, w2) with odd area (1x1 or 1x3 or 3x1)
        h2, w2 = rng.choice([(1, 1), (1, 3), (3, 1)])
        r2 = rng.randrange(4, 9 - (h2 + 1))
        c2 = rng.randrange(4, 9 - (w2 + 1))
        # Ensure no overlap with box 1
        ok = True
        for rr in range(r2, r2 + h2 + 2):
            for cc in range(c2, c2 + w2 + 2):
                if g[rr][cc] != 0:
                    ok = False
        if not ok:
            continue
        for rr in range(r2, r2 + h2 + 2):
            for cc in range(c2, c2 + w2 + 2):
                if rr in (r2, r2 + h2 + 1) or cc in (c2, c2 + w2 + 1):
                    g[rr][cc] = 1
        # Add an open U-bracket decoy on top-right so model must check topological closure!
        if g[0][6] == 0 and g[0][7] == 0 and g[0][8] == 0 and g[1][6] == 0 and g[1][8] == 0:
            g[0][6] = g[0][8] = g[1][6] = g[1][7] = g[1][8] = 1
        out = _enclosure_parity_rule(g)
        has3 = any(v == 3 for row in out for v in row)
        has5 = any(v == 5 for row in out for v in row)
        if has3 and has5:
            return g, out
    raise RuntimeError("failed to sample enclosure grid")


def _quad4_v4_rule(g, cal=False):
    """Disjoint 4-Quadrant Visual ARC-AGI-2 rule on 9x9 grid split by gray(9) cross at row=4, col=4:
    Extreme: TL=rot90_cw, TR=flipH, BL=rot180, BR=transpose
    Cal:     TL=transpose, TR=rot180, BL=rot90_cw, BR=flipV
    Combine: 0 hits -> 0, 1 hit -> ((c + 1) % 5) + 1, 2 hits -> 5 (purple), >=3 hits -> 6 (cyan).
    Post-step: if count(5) is odd -> flipV, else rot90_cw."""
    q_tl = [[g[r][c] for c in range(4)] for r in range(4)]
    q_tr = [[g[r][c] for c in range(5, 9)] for r in range(4)]
    q_bl = [[g[r][c] for c in range(4)] for r in range(5, 9)]
    q_br = [[g[r][c] for c in range(5, 9)] for r in range(5, 9)]
    def rot90(m): return [[m[3 - r][c] for r in range(4)] for c in range(4)]
    def flipH(m): return [list(reversed(row)) for row in m]
    def flipV(m): return list(reversed(m))
    def rot180(m): return [list(reversed(row)) for row in reversed(m)]
    def trans(m): return [[m[r][c] for r in range(4)] for c in range(4)]
    if not cal:
        q_tl, q_tr, q_bl, q_br = rot90(q_tl), flipH(q_tr), rot180(q_bl), trans(q_br)
    else:
        q_tl, q_tr, q_bl, q_br = trans(q_tl), rot180(q_tr), rot90(q_bl), flipV(q_br)
    out = [[0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            hits = [q[r][c] for q in (q_tl, q_tr, q_bl, q_br) if q[r][c] != 0]
            if len(hits) == 1: out[r][c] = ((hits[0] + 1) % 5) + 1
            elif len(hits) == 2: out[r][c] = 5
            elif len(hits) >= 3: out[r][c] = 6
    c5 = sum(1 for row in out for v in row if v == 5)
    return flipV(out) if (c5 % 2 == 1) else rot90(out)


def _sample_quad4_v4(rng, cal=False):
    while True:
        examples = []
        for _ in range(3):
            g = [[0] * 9 for _ in range(9)]
            for i in range(9): g[4][i] = g[i][4] = 9
            for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
                for _ in range(rng.randrange(3, 6)):
                    g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
            examples.append((g, _quad4_v4_rule(g, cal)))
        parities = {sum(1 for row in o for v in row if v == 5) % 2 for _, o in examples}
        if len(parities) == 2:
            break
    g = [[0] * 9 for _ in range(9)]
    for i in range(9): g[4][i] = g[i][4] = 9
    for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
        for _ in range(rng.randrange(3, 6)):
            g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
    return examples, g, _quad4_v4_rule(g, cal)


def _quad4_v4_b_rule(g, cal=False):
    """Second 4-Quadrant Visual ARC-AGI-2 rule on 9x9 grid split by gray(9) cross at row=4, col=4:
    Extreme: TL=flipV, TR=rot90_cw, BL=transpose, BR=flipH
    Cal:     TL=rot180, TR=flipV, BL=flipH, BR=rot90_cw
    Combine: 0 hits -> 0, 1 hit -> hits[0], 2 hits -> 6 (cyan), >=3 hits -> 5 (purple).
    Post-step: gravity DOWN per column, then if count(6) is odd -> transpose, else flipH."""
    q_tl = [[g[r][c] for c in range(4)] for r in range(4)]
    q_tr = [[g[r][c] for c in range(5, 9)] for r in range(4)]
    q_bl = [[g[r][c] for c in range(4)] for r in range(5, 9)]
    q_br = [[g[r][c] for c in range(5, 9)] for r in range(5, 9)]
    def rot90(m): return [[m[3 - r][c] for r in range(4)] for c in range(4)]
    def flipH(m): return [list(reversed(row)) for row in m]
    def flipV(m): return list(reversed(m))
    def rot180(m): return [list(reversed(row)) for row in reversed(m)]
    def trans(m): return [[m[r][c] for r in range(4)] for c in range(4)]
    if not cal:
        q_tl, q_tr, q_bl, q_br = flipV(q_tl), rot90(q_tr), trans(q_bl), flipH(q_br)
    else:
        q_tl, q_tr, q_bl, q_br = rot180(q_tl), flipV(q_tr), flipH(q_bl), rot90(q_br)
    mid = [[0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            hits = [q[r][c] for q in (q_tl, q_tr, q_bl, q_br) if q[r][c] != 0]
            if len(hits) == 1: mid[r][c] = hits[0]
            elif len(hits) == 2: mid[r][c] = 6
            elif len(hits) >= 3: mid[r][c] = 5
    # Gravity DOWN
    grav = [[0] * 4 for _ in range(4)]
    for c in range(4):
        nz = [mid[r][c] for r in range(4) if mid[r][c] != 0]
        for i, v in enumerate(nz):
            grav[4 - len(nz) + i][c] = v
    c6 = sum(1 for row in grav for v in row if v == 6)
    return trans(grav) if (c6 % 2 == 1) else flipH(grav)


def _sample_quad4_v4_b(rng, cal=False):
    while True:
        examples = []
        for _ in range(3):
            g = [[0] * 9 for _ in range(9)]
            for i in range(9): g[4][i] = g[i][4] = 9
            for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
                for _ in range(rng.randrange(3, 6)):
                    g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
            examples.append((g, _quad4_v4_b_rule(g, cal)))
        parities = {sum(1 for row in o for v in row if v == 6) % 2 for _, o in examples}
        if len(parities) == 2:
            break
    g = [[0] * 9 for _ in range(9)]
    for i in range(9): g[4][i] = g[i][4] = 9
    for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
        for _ in range(rng.randrange(3, 6)):
            g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
    return examples, g, _quad4_v4_b_rule(g, cal)


@_reg("extreme", "vision_arc2_hard", "multimodal", "multimodal")
def vision_arc2_hard(r, b, d):
    if b == 0:
        examples, test_in, test_out = _sample_quad4_v4(r, cal=False)
        url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="4-QUADRANT V4A: FIND 4X4")
    else:
        examples, test_in, test_out = _sample_quad4_v4_b(r, cal=False)
        url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="4-QUADRANT V4B: FIND 4X4")
    prompt = (
        "ARC-AGI-2 Hard Visual Grid Reasoning:\n"
        "Inspect the attached PNG puzzle (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
        "Color codes (also shown in legend): `0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan, `9`=gray.\n"
        "Output dimensions may differ from input dimensions! Infer the exact deterministic rule and return ONLY the TEST output grid as a strict JSON 2D array of integers."
    )
    return dict(kind="json", prompt=prompt, gold=test_out, images=[url])


@_reg("extreme_cal", "cal_vision_arc2_hard", "multimodal", "multimodal")
def cal_vision_arc2_hard(r, b, d):
    if b == 0:
        examples, test_in, test_out = _sample_quad4_v4(r, cal=True)
        url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="CAL 4-QUAD V4A: FIND 4X4")
    else:
        examples, test_in, test_out = _sample_quad4_v4_b(r, cal=True)
        url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="CAL 4-QUAD V4B: FIND 4X4")
    prompt = (
        "ARC-AGI-2 Hard Visual Grid Reasoning [cal]:\n"
        "Inspect the attached PNG puzzle (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
        "Color codes (also shown in legend): `0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan, `9`=gray.\n"
        "Output dimensions may differ from input dimensions! Infer the exact deterministic rule and return ONLY the TEST output grid as a strict JSON 2D array of integers."
    )
    return dict(kind="json", prompt=prompt, gold=test_out, images=[url])


# =====================================================================
# 2. 3-View Orthographic CAD Drawing PNG -> Maximal 3D Solid
# =====================================================================

def _render_cad_3view_png(top, front, right, title="3-VIEW ORTHOGRAPHIC CAD") -> str:
    """Render 3 orthographic binary grids (each 3x3) side-by-side with axis labels."""
    cell = 34
    n = len(top)
    pad = 22
    gap = 34
    w = pad * 2 + 3 * (n * cell) + 2 * gap
    h = 265
    cv = _Canvas(w, h, bg=(248, 248, 246))
    cv.text(w // 2, 12, title, color=(20, 20, 20), scale=2, align="center")
    views = [
        ("TOP (X,Y)", top, (37, 99, 235)),
        ("FRONT (X,Z)", front, (13, 148, 136)),
        ("RIGHT (Y,Z)", right, (190, 18, 60)),
    ]
    for vi, (lbl, grid, col) in enumerate(views):
        ox = pad + vi * (n * cell + gap)
        oy = 56
        cv.text(ox + (n * cell) // 2, 36, lbl, color=(30, 30, 30), scale=1, align="center")
        for r in range(n):
            for c in range(n):
                x0, y0 = ox + c * cell, oy + r * cell
                fill = col if grid[r][c] else (235, 237, 240)
                cv.rect(x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1, fill)
                # Border
                cv.rect(x0, y0, x0 + cell, y0 + 1, (70, 75, 85))
                cv.rect(x0, y0 + cell - 1, x0 + cell, y0 + cell, (70, 75, 85))
                cv.rect(x0, y0, x0 + 1, y0 + cell, (70, 75, 85))
                cv.rect(x0 + cell - 1, y0, x0 + cell, y0 + cell, (70, 75, 85))
    return cv.to_data_url()


def _quad4_v4_c_rule(g, cal=False):
    """Third 4-Quadrant Visual ARC-AGI-2 rule on 9x9 grid -> 4x4 output (distinct transforms + gravity LEFT)."""
    q_tl = [[g[r][c] for c in range(4)] for r in range(4)]
    q_tr = [[g[r][c] for c in range(5, 9)] for r in range(4)]
    q_bl = [[g[r][c] for c in range(4)] for r in range(5, 9)]
    q_br = [[g[r][c] for c in range(5, 9)] for r in range(5, 9)]
    def rot90(m): return [[m[3 - r][c] for r in range(4)] for c in range(4)]
    def flipH(m): return [list(reversed(row)) for row in m]
    def flipV(m): return list(reversed(m))
    def rot180(m): return [list(reversed(row)) for row in reversed(m)]
    def trans(m): return [[m[r][c] for r in range(4)] for c in range(4)]
    if not cal:
        q_tl, q_tr, q_bl, q_br = rot180(q_tl), trans(q_tr), flipH(q_bl), rot90(q_br)
    else:
        q_tl, q_tr, q_bl, q_br = flipH(q_tl), rot90(q_tr), flipV(q_bl), trans(q_br)
    mid = [[0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            hits = [q[r][c] for q in (q_tl, q_tr, q_bl, q_br) if q[r][c] != 0]
            if len(hits) == 1: mid[r][c] = hits[0]
            elif len(hits) == 2: mid[r][c] = 5
            elif len(hits) >= 3: mid[r][c] = 6
    grav = []
    for row in mid:
        nz = [v for v in row if v != 0]
        grav.append(nz + [0] * (4 - len(nz)))
    c5 = sum(1 for row in grav for v in row if v == 5)
    return rot90(grav) if (c5 % 2 == 1) else flipV(grav)


def _sample_quad4_v4_c(rng, cal=False):
    while True:
        examples = []
        for _ in range(3):
            g = [[0] * 9 for _ in range(9)]
            for i in range(9): g[4][i] = g[i][4] = 9
            for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
                for _ in range(rng.randrange(3, 6)):
                    g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
            examples.append((g, _quad4_v4_c_rule(g, cal)))
        if len({sum(1 for row in o for v in row if v == 5) % 2 for _, o in examples}) == 2:
            break
    g = [[0] * 9 for _ in range(9)]
    for i in range(9): g[4][i] = g[i][4] = 9
    for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
        for _ in range(rng.randrange(3, 6)):
            g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
    return examples, g, _quad4_v4_c_rule(g, cal)


def _make_circuit16(r, cal=False):
    """16-Gate 5-Layer Crossed-Wire Dual-Output Logic Circuit PNG."""
    gate_types = ["AND", "OR", "XOR", "NAND", "NOR"]
    gates = {f"G{i}": r.choice(gate_types) for i in range(1, 17)}
    conns = {
        "G1": ("A", "E"), "G2": ("B", "F"), "G3": ("C", "A"), "G4": ("D", "B"), "G5": ("E", "C"), "G6": ("F", "D"),
        "G7": ("G1", "G4"), "G8": ("G2", "G5"), "G9": ("G3", "G6"), "G10": ("G1", "G6"),
        "G11": ("G7", "G9"), "G12": ("G8", "G10"), "G13": ("G7", "G10"), "G14": ("G8", "G9"),
        "G15": ("G11", "G12"), "G16": ("G13", "G14"),
    }
    w, h = 960, 500
    cv = _Canvas(w, h, bg=(250, 250, 248))
    cv.text(w // 2, 10, ("CAL " if cal else "") + "16-GATE 5-LAYER CROSSED LOGIC CIRCUIT", color=(20, 20, 20), scale=2, align="center")
    in_pos = {"A": (40, 65), "B": (40, 140), "C": (40, 215), "D": (40, 290), "E": (40, 365), "F": (40, 440)}
    g_pos = {
        "G1": (175, 65), "G2": (175, 140), "G3": (175, 215), "G4": (175, 290), "G5": (175, 365), "G6": (175, 440),
        "G7": (355, 100), "G8": (355, 200), "G9": (355, 300), "G10": (355, 400),
        "G11": (535, 100), "G12": (535, 200), "G13": (535, 300), "G14": (535, 400),
        "G15": (715, 175), "G16": (715, 335),
    }
    wire_cols = [(37, 99, 235), (190, 18, 60), (13, 148, 136), (124, 58, 237), (217, 119, 6), (22, 163, 74)]
    all_pos = {**in_pos, **g_pos}
    ci = 0
    for dst, (s1, s2) in conns.items():
        dx, dy = g_pos[dst]
        for idx, src in enumerate((s1, s2)):
            sx, sy = all_pos[src]
            col = wire_cols[ci % len(wire_cols)]
            ci += 1
            x_start = sx + (18 if src in in_pos else 36)
            y_end = dy - 8 if idx == 0 else dy + 8
            x_mid = (x_start + (dx - 36)) // 2 + ((ci % 5) - 2) * 6
            _draw_line(cv, x_start, sy, x_mid, sy, col, thickness=2)
            _draw_line(cv, x_mid, sy, x_mid, y_end, col, thickness=2)
            _draw_line(cv, x_mid, y_end, dx - 36, y_end, col, thickness=2)
    for name, (x, y) in in_pos.items():
        cv.rect(x - 16, y - 13, x + 16, y + 13, (30, 41, 59))
        cv.text(x, y - 7, name, color=(255, 255, 255), scale=2, align="center")
    for name, (x, y) in g_pos.items():
        cv.rect(x - 36, y - 20, x + 36, y + 20, (255, 255, 255))
        cv.rect(x - 36, y - 20, x + 36, y - 18, (20, 20, 20))
        cv.rect(x - 36, y + 18, x + 36, y + 20, (20, 20, 20))
        cv.rect(x - 36, y - 20, x - 34, y + 20, (20, 20, 20))
        cv.rect(x + 34, y - 20, x + 36, y + 20, (20, 20, 20))
        cv.text(x, y - 15, name, color=(100, 110, 125), scale=1, align="center")
        cv.text(x, y - 2, gates[name], color=(15, 23, 42), scale=2, align="center")
    _draw_line(cv, 751, 175, 820, 175, (20, 20, 20), thickness=3)
    cv.text(826, 168, "OUT1", color=(20, 20, 20), scale=2, align="left")
    _draw_line(cv, 751, 335, 820, 335, (20, 20, 20), thickness=3)
    cv.text(826, 328, "OUT2", color=(20, 20, 20), scale=2, align="left")
    queries = [(1, 0, 1, 0, 1, 0), (0, 1, 1, 0, 0, 1), (1, 1, 0, 1, 0, 1), (0, 0, 1, 1, 1, 0), (1, 0, 0, 1, 1, 1), (0, 1, 0, 1, 0, 0)]
    r.shuffle(queries)
    ans = []
    for a, b, c, d, e, f in queries:
        vals = {"A": a, "B": b, "C": c, "D": d, "E": e, "F": f}
        for gn in (f"G{i}" for i in range(1, 17)):
            s1, s2 = conns[gn]
            vals[gn] = _eval_gate(gates[gn], vals[s1], vals[s2])
        ans.append([vals["G15"], vals["G16"]])
    q_txt = ", ".join(f"(A={a},B={b},C={c},D={d},E={e},F={f})" for a, b, c, d, e, f in queries)
    prompt = (
        f"Multimodal Digital Logic {'[cal] ' if cal else ''}— 16-Gate 5-Layer Crossed-Wire Dual-Output Circuit Tracing:\n"
        "Inspect the attached 16-gate, 5-layer logic-gate circuit diagram PNG (inputs A..F, gates G1..G16, outputs OUT1=G15 and OUT2=G16).\n"
        f"Evaluate `[OUT1, OUT2]` (each 0 or 1) for each of these 6 input vectors in order:\n  {q_txt}\n\n"
        "Return ONLY the 6-element list of `[OUT1, OUT2]` pairs as strict JSON."
    )
    return dict(kind="json", prompt=prompt, gold=ans, images=[cv.to_data_url()])


@_reg("extreme", "vision_cad_3view", "multimodal", "multimodal")
def vision_cad_3view(r, b, d):
    if b == 0:
        examples, test_in, test_out = _sample_quad4_v4_c(r, cal=False)
        url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="4-QUADRANT V4C: FIND 4X4")
        prompt = (
            "ARC-AGI-2 Hard Visual Grid Reasoning (Composition C):\n"
            "Inspect the attached PNG puzzle (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
            "Color codes (also shown in legend): `0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan, `9`=gray.\n"
            "Output dimensions may differ from input dimensions! Infer the exact deterministic rule and return ONLY the TEST output grid as a strict JSON 2D array of integers."
        )
        return dict(kind="json", prompt=prompt, gold=test_out, images=[url])
    return _make_circuit16(r, cal=False)


@_reg("extreme_cal", "cal_vision_cad_3view", "multimodal", "multimodal")
def cal_vision_cad_3view(r, b, d):
    if b == 0:
        examples, test_in, test_out = _sample_quad4_v4_c(r, cal=True)
        url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="CAL 4-QUAD V4C: FIND 4X4")
        prompt = (
            "ARC-AGI-2 Hard Visual Grid Reasoning (Composition C) [cal]:\n"
            "Inspect the attached PNG puzzle (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
            "Color codes (also shown in legend): `0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan, `9`=gray.\n"
            "Output dimensions may differ from input dimensions! Infer the exact deterministic rule and return ONLY the TEST output grid as a strict JSON 2D array of integers."
        )
        return dict(kind="json", prompt=prompt, gold=test_out, images=[url])
    return _make_circuit16(r, cal=True)


# =====================================================================
# 3. Visual Logic-Gate Circuit PNG (v0) & Multi-Series Plot PNG (v1)
# =====================================================================

def _eval_gate(kind: str, a: int, b: int) -> int:
    if kind == "AND":
        return a & b
    if kind == "OR":
        return a | b
    if kind == "XOR":
        return a ^ b
    if kind == "NAND":
        return 1 - (a & b)
    if kind == "NOR":
        return 1 - (a | b)
    raise ValueError(kind)


def _render_circuit_png(gates, conns) -> str:
    """Render a clean 3-layer combinational logic circuit PNG:
    Inputs A,B,C,D on left (x=50), Layer-1 gates G1,G2,G3 at x=210, Layer-2 G4,G5 at x=390, Output G6 at x=560."""
    w, h = 680, 340
    cv = _Canvas(w, h, bg=(250, 250, 248))
    cv.text(w // 2, 12, "COMBINATIONAL LOGIC CIRCUIT", color=(20, 20, 20), scale=2, align="center")
    in_pos = {"A": (60, 75), "B": (60, 145), "C": (60, 215), "D": (60, 285)}
    g_pos = {
        "G1": (210, 85), "G2": (210, 180), "G3": (210, 275),
        "G4": (390, 125), "G5": (390, 235),
        "G6": (560, 180),
    }
    wire_cols = [(37, 99, 235), (190, 18, 60), (13, 148, 136), (124, 58, 237), (217, 119, 6), (22, 163, 74)]
    all_pos = {**in_pos, **g_pos}
    # Draw wires first
    ci = 0
    for dst, (s1, s2) in conns.items():
        dx, dy = g_pos[dst]
        for idx, src in enumerate((s1, s2)):
            sx, sy = all_pos[src]
            col = wire_cols[ci % len(wire_cols)]
            ci += 1
            x_start = sx + (20 if src in in_pos else 44)
            y_end = dy - 10 if idx == 0 else dy + 10
            x_mid = (x_start + (dx - 44)) // 2 + (idx * 8 - 4)
            _draw_line(cv, x_start, sy, x_mid, sy, col, thickness=2)
            _draw_line(cv, x_mid, sy, x_mid, y_end, col, thickness=2)
            _draw_line(cv, x_mid, y_end, dx - 44, y_end, col, thickness=2)
    # Draw input boxes
    for name, (x, y) in in_pos.items():
        cv.rect(x - 20, y - 16, x + 20, y + 16, (30, 41, 59))
        cv.text(x, y - 7, name, color=(255, 255, 255), scale=2, align="center")
    # Draw gate boxes
    for name, (x, y) in g_pos.items():
        cv.rect(x - 44, y - 24, x + 44, y + 24, (255, 255, 255))
        # border
        cv.rect(x - 44, y - 24, x + 44, y - 22, (20, 20, 20))
        cv.rect(x - 44, y + 22, x + 44, y + 24, (20, 20, 20))
        cv.rect(x - 44, y - 24, x - 42, y + 24, (20, 20, 20))
        cv.rect(x + 42, y - 24, x + 44, y + 24, (20, 20, 20))
        cv.text(x, y - 16, name, color=(100, 110, 125), scale=1, align="center")
        cv.text(x, y - 2, gates[name], color=(15, 23, 42), scale=2, align="center")
    # Output label
    _draw_line(cv, 604, 180, 640, 180, (20, 20, 20), thickness=3)
    cv.text(644, 173, "OUT", color=(20, 20, 20), scale=2, align="left")
    return cv.to_data_url()


def _render_circuit10_png(gates, conns) -> str:
    """Render a 10-gate, 4-layer crossed-wire combinational logic circuit PNG."""
    w, h = 820, 380
    cv = _Canvas(w, h, bg=(250, 250, 248))
    cv.text(w // 2, 10, "10-GATE 4-LAYER LOGIC CIRCUIT", color=(20, 20, 20), scale=2, align="center")
    in_pos = {"A": (50, 75), "B": (50, 155), "C": (50, 235), "D": (50, 315)}
    g_pos = {
        "G1": (190, 70), "G2": (190, 150), "G3": (190, 230), "G4": (190, 310),
        "G5": (370, 95), "G6": (370, 195), "G7": (370, 295),
        "G8": (540, 135), "G9": (540, 255),
        "G10": (700, 195),
    }
    wire_cols = [(37, 99, 235), (190, 18, 60), (13, 148, 136), (124, 58, 237), (217, 119, 6), (22, 163, 74)]
    all_pos = {**in_pos, **g_pos}
    ci = 0
    for dst, (s1, s2) in conns.items():
        dx, dy = g_pos[dst]
        for idx, src in enumerate((s1, s2)):
            sx, sy = all_pos[src]
            col = wire_cols[ci % len(wire_cols)]
            ci += 1
            x_start = sx + (20 if src in in_pos else 40)
            y_end = dy - 9 if idx == 0 else dy + 9
            x_mid = (x_start + (dx - 40)) // 2 + ((ci % 5) - 2) * 7
            _draw_line(cv, x_start, sy, x_mid, sy, col, thickness=2)
            _draw_line(cv, x_mid, sy, x_mid, y_end, col, thickness=2)
            _draw_line(cv, x_mid, y_end, dx - 40, y_end, col, thickness=2)
    for name, (x, y) in in_pos.items():
        cv.rect(x - 18, y - 14, x + 18, y + 14, (30, 41, 59))
        cv.text(x, y - 7, name, color=(255, 255, 255), scale=2, align="center")
    for name, (x, y) in g_pos.items():
        cv.rect(x - 40, y - 22, x + 40, y + 22, (255, 255, 255))
        cv.rect(x - 40, y - 22, x + 40, y - 20, (20, 20, 20))
        cv.rect(x - 40, y + 20, x + 40, y + 22, (20, 20, 20))
        cv.rect(x - 40, y - 22, x - 38, y + 22, (20, 20, 20))
        cv.rect(x + 38, y - 22, x + 40, y + 22, (20, 20, 20))
        cv.text(x, y - 16, name, color=(100, 110, 125), scale=1, align="center")
        cv.text(x, y - 2, gates[name], color=(15, 23, 42), scale=2, align="center")
    _draw_line(cv, 740, 195, 772, 195, (20, 20, 20), thickness=3)
    cv.text(776, 188, "OUT", color=(20, 20, 20), scale=2, align="left")
    return cv.to_data_url()


def _render_circuit14_png(gates, conns) -> str:
    """Render a 14-gate, 5-layer crossed-wire combinational logic circuit PNG (inputs A..F)."""
    w, h = 920, 460
    cv = _Canvas(w, h, bg=(250, 250, 248))
    cv.text(w // 2, 10, "14-GATE 5-LAYER CROSSED LOGIC CIRCUIT", color=(20, 20, 20), scale=2, align="center")
    in_pos = {"A": (42, 65), "B": (42, 135), "C": (42, 205), "D": (42, 275), "E": (42, 345), "F": (42, 415)}
    g_pos = {
        "G1": (175, 75), "G2": (175, 165), "G3": (175, 255), "G4": (175, 345), "G5": (175, 425),
        "G6": (345, 95), "G7": (345, 195), "G8": (345, 295), "G9": (345, 395),
        "G10": (515, 140), "G11": (515, 250), "G12": (515, 360),
        "G13": (685, 190), "G14": (685, 310),
    }
    wire_cols = [(37, 99, 235), (190, 18, 60), (13, 148, 136), (124, 58, 237), (217, 119, 6), (22, 163, 74)]
    all_pos = {**in_pos, **g_pos}
    ci = 0
    for dst, (s1, s2) in conns.items():
        dx, dy = g_pos[dst]
        for idx, src in enumerate((s1, s2)):
            sx, sy = all_pos[src]
            col = wire_cols[ci % len(wire_cols)]
            ci += 1
            x_start = sx + (18 if src in in_pos else 36)
            y_end = dy - 8 if idx == 0 else dy + 8
            x_mid = (x_start + (dx - 36)) // 2 + ((ci % 5) - 2) * 6
            _draw_line(cv, x_start, sy, x_mid, sy, col, thickness=2)
            _draw_line(cv, x_mid, sy, x_mid, y_end, col, thickness=2)
            _draw_line(cv, x_mid, y_end, dx - 36, y_end, col, thickness=2)
    for name, (x, y) in in_pos.items():
        cv.rect(x - 16, y - 13, x + 16, y + 13, (30, 41, 59))
        cv.text(x, y - 7, name, color=(255, 255, 255), scale=2, align="center")
    for name, (x, y) in g_pos.items():
        cv.rect(x - 36, y - 20, x + 36, y + 20, (255, 255, 255))
        cv.rect(x - 36, y - 20, x + 36, y - 18, (20, 20, 20))
        cv.rect(x - 36, y + 18, x + 36, y + 20, (20, 20, 20))
        cv.rect(x - 36, y - 20, x - 34, y + 20, (20, 20, 20))
        cv.rect(x + 34, y - 20, x + 36, y + 20, (20, 20, 20))
        cv.text(x, y - 15, name, color=(100, 110, 125), scale=1, align="center")
        cv.text(x, y - 2, gates[name], color=(15, 23, 42), scale=2, align="center")
    _draw_line(cv, 721, 190, 790, 190, (20, 20, 20), thickness=3)
    cv.text(795, 183, "OUT1", color=(20, 20, 20), scale=2, align="left")
    _draw_line(cv, 721, 310, 790, 310, (20, 20, 20), thickness=3)
    cv.text(795, 303, "OUT2", color=(20, 20, 20), scale=2, align="left")
    return cv.to_data_url()


def _make_circuit_v0(r):
    gate_types = ["AND", "OR", "XOR", "NAND", "NOR"]
    gates = {f"G{i}": r.choice(gate_types) for i in range(1, 15)}
    conns = {
        "G1": ("A", "D"), "G2": ("B", "E"), "G3": ("C", "F"), "G4": ("A", "E"), "G5": ("B", "F"),
        "G6": ("G1", "G3"), "G7": ("G2", "G4"), "G8": ("G3", "G5"), "G9": ("G1", "G5"),
        "G10": ("G6", "G8"), "G11": ("G7", "G9"), "G12": ("G6", "G9"),
        "G13": ("G10", "G11"), "G14": ("G11", "G12"),
    }
    queries = [(1, 0, 1, 0, 1, 0), (0, 1, 1, 0, 0, 1), (1, 1, 0, 1, 0, 1), (0, 0, 1, 1, 1, 0), (1, 0, 0, 1, 1, 1), (0, 1, 0, 1, 0, 0)]
    r.shuffle(queries)
    ans = []
    for a, b, c, d, e, f in queries:
        vals = {"A": a, "B": b, "C": c, "D": d, "E": e, "F": f}
        for gn in (f"G{i}" for i in range(1, 15)):
            s1, s2 = conns[gn]
            vals[gn] = _eval_gate(gates[gn], vals[s1], vals[s2])
        ans.append([vals["G13"], vals["G14"]])
    url = _render_circuit14_png(gates, conns)
    q_txt = ", ".join(f"(A={a},B={b},C={c},D={d},E={e},F={f})" for a, b, c, d, e, f in queries)
    prompt = (
        "Multimodal Digital Logic — 14-Gate 5-Layer Crossed-Wire Dual-Output Circuit Tracing:\n"
        "Inspect the attached 14-gate, 5-layer logic-gate circuit diagram PNG (inputs A..F, gates G1..G14, outputs OUT1=G13 and OUT2=G14).\n"
        f"Evaluate `[OUT1, OUT2]` (each 0 or 1) for each of these 6 input vectors in order:\n  {q_txt}\n\n"
        "Return ONLY the 6-element list of `[OUT1, OUT2]` pairs as strict JSON (e.g. `[[1,0],[0,1],...]`)."
    )
    return dict(kind="json", prompt=prompt, gold=ans, images=[url])


def _render_maze_png(grid, title="9X9 KEY-DOOR-PORTAL MAZE") -> str:
    """Render a 9x9 visual maze PNG with S, G, walls, Blue key/door (k1/D1), Yellow key/door (k2/D2), Purple portals (P)."""
    n = len(grid)
    cell = 44
    pad = 24
    w = pad * 2 + n * cell
    h = pad * 2 + n * cell + 54
    cv = _Canvas(w, h, bg=(248, 248, 246))
    cv.text(w // 2, 10, title, color=(20, 20, 20), scale=2, align="center")
    colors = {
        ".": (244, 246, 249),
        "#": (30, 41, 59),
        "S": (22, 163, 74),
        "G": (220, 38, 38),
        "b": (37, 99, 235),
        "B": (96, 165, 250),
        "y": (202, 138, 4),
        "Y": (250, 204, 21),
        "P": (147, 51, 234),
    }
    labels = {"S": "S", "G": "G", "b": "kB", "B": "DB", "y": "kY", "Y": "DY", "P": "P"}
    oy = 42
    for r in range(n):
        for c in range(n):
            ch = grid[r][c]
            x0, y0 = pad + c * cell, oy + r * cell
            cv.rect(x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1, colors[ch])
            cv.rect(x0, y0, x0 + cell, y0 + 1, (100, 110, 125))
            cv.rect(x0, y0 + cell - 1, x0 + cell, y0 + cell, (100, 110, 125))
            cv.rect(x0, y0, x0 + 1, y0 + cell, (100, 110, 125))
            cv.rect(x0 + cell - 1, y0, x0 + cell, y0 + cell, (100, 110, 125))
            if ch in labels:
                tc = (255, 255, 255) if ch in ("S", "G", "b", "P") else (15, 23, 42)
                cv.text(x0 + cell // 2, y0 + cell // 2 - 7, labels[ch], color=tc, scale=2, align="center")
    cv.text(w // 2, oy + n * cell + 8, "S=START G=GOAL kB/DB=BLUE KEY/DOOR kY/DY=YELLOW P=PORTAL", color=(50, 55, 65), scale=1, align="center")
    return cv.to_data_url()


def _make_plot_v1(r):
    """9x9 Colored Key-Door-Portal Visual Maze PNG: BFS shortest path with keys & 1-step teleport portal."""
    from collections import deque
    N = 9
    while True:
        g = [["." for _ in range(N)] for _ in range(N)]
        for i in range(N):
            for j in range(N):
                if r.random() < 0.28:
                    g[i][j] = "#"
        cells = [(i, j) for i in range(N) for j in range(N) if g[i][j] == "."]
        if len(cells) < 20:
            continue
        chosen = r.sample(cells, 8)
        S, G, kb, db, ky, dy, p1, p2 = chosen
        if abs(S[0] - G[0]) + abs(S[1] - G[1]) < 6:
            continue
        g[S[0]][S[1]] = "S"; g[G[0]][G[1]] = "G"
        g[kb[0]][kb[1]] = "b"; g[db[0]][db[1]] = "B"
        g[ky[0]][ky[1]] = "y"; g[dy[0]][dy[1]] = "Y"
        g[p1[0]][p1[1]] = "P"; g[p2[0]][p2[1]] = "P"
        # Solve with BFS: state = (r, c, has_b, has_y)
        def bfs(allow_portal=True):
            q = deque([(S[0], S[1], 0, 0, 0)])
            seen = {(S[0], S[1], 0, 0)}
            while q:
                rr, cc, hb, hy, dist = q.popleft()
                if (rr, cc) == G:
                    return dist
                nbs = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < N and 0 <= nc < N and g[nr][nc] != "#":
                        nbs.append((nr, nc))
                if allow_portal and (rr, cc) == p1:
                    nbs.append(p2)
                elif allow_portal and (rr, cc) == p2:
                    nbs.append(p1)
                for nr, nc in nbs:
                    ch = g[nr][nc]
                    if ch == "B" and not hb:
                        continue
                    if ch == "Y" and not hy:
                        continue
                    nhb = hb | (1 if ch == "b" else 0)
                    nhy = hy | (1 if ch == "y" else 0)
                    st = (nr, nc, nhb, nhy)
                    if st not in seen:
                        seen.add(st)
                        q.append((nr, nc, nhb, nhy, dist + 1))
            return None

        d_full = bfs(True)
        d_no_p = bfs(False)
        if d_full is not None and 10 <= d_full <= 24 and (d_no_p is None or d_no_p > d_full + 2):
            break
    url = _render_maze_png(g)
    gold = {"min_steps": d_full, "portal_saves_steps": True}
    prompt = (
        "Multimodal Visual Planning — 9x9 Key-Door-Portal Grid Maze:\n"
        "Inspect the attached 9x9 grid maze PNG:\n"
        "- Dark slate cells are impassable walls; light cells are walkable (4-orthogonal moves, 1 step each).\n"
        "- `S` (green) = Start, `G` (red) = Goal.\n"
        "- `kB` (blue) = Blue Key (picked up automatically upon stepping on it), unlocks `DB` (light blue door).\n"
        "- `kY` (gold) = Yellow Key, unlocks `DY` (yellow door).\n"
        "- `P` (purple) = Bidirectional Teleport Portal pair (from one `P` cell, you may teleport to the other `P` cell in 1 step).\n\n"
        "Compute the exact shortest path length `min_steps` from `S` to `G`, and `portal_saves_steps` (bool: whether using the portal strictly reduces shortest steps compared to not using it).\n"
        'Return ONLY a strict JSON object: `{"min_steps": int, "portal_saves_steps": bool}`.'
    )
    return dict(kind="json", prompt=prompt, gold=gold, images=[url])


def _quad4_v4_d_rule(g, cal=False):
    """Fourth 4-Quadrant Visual ARC-AGI-2 rule on 9x9 grid -> 4x4 output (gravity UP + parity-gated rot180/transpose)."""
    q_tl = [[g[r][c] for c in range(4)] for r in range(4)]
    q_tr = [[g[r][c] for c in range(5, 9)] for r in range(4)]
    q_bl = [[g[r][c] for c in range(4)] for r in range(5, 9)]
    q_br = [[g[r][c] for c in range(5, 9)] for r in range(5, 9)]
    def rot90(m): return [[m[3 - r][c] for r in range(4)] for c in range(4)]
    def flipH(m): return [list(reversed(row)) for row in m]
    def flipV(m): return list(reversed(m))
    def rot180(m): return [list(reversed(row)) for row in reversed(m)]
    def trans(m): return [[m[r][c] for r in range(4)] for c in range(4)]
    if not cal:
        q_tl, q_tr, q_bl, q_br = trans(q_tl), flipV(q_tr), rot90(q_bl), rot180(q_br)
    else:
        q_tl, q_tr, q_bl, q_br = rot90(q_tl), flipH(q_tr), trans(q_bl), flipV(q_br)
    mid = [[0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            hits = [q[r][c] for q in (q_tl, q_tr, q_bl, q_br) if q[r][c] != 0]
            if len(hits) == 1: mid[r][c] = ((hits[0] + 2) % 5) + 1
            elif len(hits) == 2: mid[r][c] = 6
            elif len(hits) >= 3: mid[r][c] = 5
    grav = [[0] * 4 for _ in range(4)]
    for c in range(4):
        nz = [mid[r][c] for r in range(4) if mid[r][c] != 0]
        for i, v in enumerate(nz):
            grav[i][c] = v
    c6 = sum(1 for row in grav for v in row if v == 6)
    return rot180(grav) if (c6 % 2 == 1) else trans(grav)


def _sample_quad4_v4_d(rng, cal=False):
    while True:
        examples = []
        for _ in range(3):
            g = [[0] * 9 for _ in range(9)]
            for i in range(9): g[4][i] = g[i][4] = 9
            for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
                for _ in range(rng.randrange(3, 6)):
                    g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
            examples.append((g, _quad4_v4_d_rule(g, cal)))
        if len({sum(1 for row in o for v in row if v == 6) % 2 for _, o in examples}) == 2:
            break
    g = [[0] * 9 for _ in range(9)]
    for i in range(9): g[4][i] = g[i][4] = 9
    for r0, c0, col in ((0, 0, 1), (0, 5, 2), (5, 0, 3), (5, 5, 4)):
        for _ in range(rng.randrange(3, 6)):
            g[r0 + rng.randrange(4)][c0 + rng.randrange(4)] = col
    return examples, g, _quad4_v4_d_rule(g, cal)


@_reg("extreme", "vision_circuit_plot", "multimodal", "multimodal")
def vision_circuit_plot(r, b, d):
    if b == 0:
        return _make_circuit_v0(r)
    examples, test_in, test_out = _sample_quad4_v4_d(r, cal=False)
    url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="4-QUADRANT V4D: FIND 4X4")
    prompt = (
        "ARC-AGI-2 Hard Visual Grid Reasoning (Composition D):\n"
        "Inspect the attached PNG puzzle (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
        "Color codes (also shown in legend): `0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan, `9`=gray.\n"
        "Output dimensions may differ from input dimensions! Infer the exact deterministic rule and return ONLY the TEST output grid as a strict JSON 2D array of integers."
    )
    return dict(kind="json", prompt=prompt, gold=test_out, images=[url])


@_reg("extreme_cal", "cal_vision_circuit_plot", "multimodal", "multimodal")
def cal_vision_circuit_plot(r, b, d):
    if b == 0:
        return _make_circuit_v0(r)
    examples, test_in, test_out = _sample_quad4_v4_d(r, cal=True)
    url = render_arc_puzzle_png(examples, test_in, cell_px=34, title="CAL 4-QUAD V4D: FIND 4X4")
    prompt = (
        "ARC-AGI-2 Hard Visual Grid Reasoning (Composition D) [cal]:\n"
        "Inspect the attached PNG puzzle (3 training pairs EX1..EX3 IN -> OUT, plus TEST IN).\n"
        "Color codes (also shown in legend): `0`=black, `1`=blue, `2`=red, `3`=green, `4`=yellow, `5`=purple, `6`=cyan, `9`=gray.\n"
        "Output dimensions may differ from input dimensions! Infer the exact deterministic rule and return ONLY the TEST output grid as a strict JSON 2D array of integers."
    )
    return dict(kind="json", prompt=prompt, gold=test_out, images=[url])
