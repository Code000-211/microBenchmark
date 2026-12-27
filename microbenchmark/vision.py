"""Pure-stdlib PNG renderer for deterministic multimodal benchmark tasks.

Generates crisp, high-contrast RGBA/RGB PNG images as `data:image/png;base64,...`
data URLs using only `base64`, `struct`, and `zlib` (zero external dependencies).
"""
import base64
import struct
import zlib

# Compact 5x7 uppercase/digit/symbol bitmap font (each row is 5 bits, MSB left).
_FONT_5X7 = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8),
    ",": (0, 0, 0, 0, 4, 4, 8),
    "-": (0, 0, 0, 31, 0, 0, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    ".": (0, 0, 0, 0, 0, 12, 12),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "%": (25, 25, 2, 4, 8, 19, 19),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 2, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
}


class _Canvas:
    """Simple RGB pixel buffer with integer drawing primitives."""

    def __init__(self, width: int, height: int, bg=(255, 255, 255)):
        self.w = int(width)
        self.h = int(height)
        r, g, b = bg
        self.buf = bytearray([r, g, b]) * (self.w * self.h)

    def rect(self, x0: int, y0: int, x1: int, y1: int, color):
        x0 = max(0, int(x0))
        y0 = max(0, int(y0))
        x1 = min(self.w, int(x1))
        y1 = min(self.h, int(y1))
        if x1 <= x0 or y1 <= y0:
            return
        row_bytes = bytes(color) * (x1 - x0)
        stride = self.w * 3
        for y in range(y0, y1):
            off = y * stride + x0 * 3
            self.buf[off:off + len(row_bytes)] = row_bytes

    def text(self, x: int, y: int, label: str, color=(24, 24, 22), scale: int = 2, align: str = "left"):
        s = str(label).upper()
        tw = len(s) * 6 * scale - scale
        if align == "center":
            x -= tw // 2
        elif align == "right":
            x -= tw
        cx = int(x)
        cy = int(y)
        for ch in s:
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for ry, bits in enumerate(glyph):
                for rx in range(5):
                    if bits & (1 << (4 - rx)):
                        self.rect(cx + rx * scale, cy + ry * scale,
                                  cx + (rx + 1) * scale, cy + (ry + 1) * scale, color)
            cx += 6 * scale

    def to_png_bytes(self) -> bytes:
        def chunk(tag: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        stride = self.w * 3
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type 0 (None)
            raw.extend(self.buf[y * stride:(y + 1) * stride])
        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
            + chunk(b"IEND", b"")
        )

    def to_data_url(self) -> str:
        return "data:image/png;base64," + base64.b64encode(self.to_png_bytes()).decode("ascii")


_BAR_PALETTE = (
    (13, 148, 136),   # teal
    (217, 119, 6),    # amber
    (37, 99, 235),    # blue
    (190, 18, 60),    # rose
    (124, 58, 237),   # violet
    (22, 163, 74),    # green
)


def render_bar_chart_png(labels, values, *, title="METRICS", y_max=None, y_step=10) -> str:
    """Render a crisp bar chart PNG whose heights encode exact integer values visually."""
    w, h = 640, 360
    pad_l, pad_r, pad_t, pad_b = 72, 32, 54, 62
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    cv = _Canvas(w, h, bg=(252, 252, 250))

    top_val = int(y_max) if y_max is not None else max(y_step, ((max(values) + y_step - 1) // y_step) * y_step)
    cv.text(w // 2, 18, title, color=(24, 24, 22), scale=2, align="center")

    # Gridlines & Y-axis ticks (exact multiples of y_step so bars align cleanly)
    for yv in range(0, top_val + 1, y_step):
        yy = pad_t + plot_h - int(round((yv / top_val) * plot_h))
        cv.rect(pad_l, yy, w - pad_r, yy + (2 if yv == 0 else 1),
                (40, 40, 36) if yv == 0 else (218, 214, 206))
        cv.text(pad_l - 10, yy - 7, str(yv), color=(70, 68, 62), scale=2, align="right")

    # Subtle half-step ticks to make reading heights unambiguous without printing bar values
    half = y_step // 2
    if half >= 1 and y_step % 2 == 0:
        for yv in range(half, top_val, y_step):
            yy = pad_t + plot_h - int(round((yv / top_val) * plot_h))
            cv.rect(pad_l - 5, yy, pad_l, yy + 1, (140, 136, 128))
            for xx in range(pad_l, w - pad_r, 8):
                cv.rect(xx, yy, min(xx + 4, w - pad_r), yy + 1, (232, 228, 222))

    # Y-axis line
    cv.rect(pad_l, pad_t, pad_l + 2, pad_t + plot_h + 1, (40, 40, 36))

    n = len(labels)
    slot_w = plot_w / max(1, n)
    bar_w = int(slot_w * 0.56)
    for i, (lbl, val) in enumerate(zip(labels, values)):
        cx = int(pad_l + (i + 0.5) * slot_w)
        x0 = cx - bar_w // 2
        x1 = x0 + bar_w
        bh = int(round((val / top_val) * plot_h))
        y0 = pad_t + plot_h - bh
        cv.rect(x0, y0, x1, pad_t + plot_h, _BAR_PALETTE[i % len(_BAR_PALETTE)])
        cv.text(cx, pad_t + plot_h + 16, lbl, color=(24, 24, 22), scale=2, align="center")

    return cv.to_data_url()


def render_stacked_bar_chart_png(labels, series_names, segments, *, title="LATENCY BREAKDOWN", y_max=100, y_step=20) -> str:
    """Render a crisp stacked bar chart PNG. Segment heights encode exact multiples of 5 visually (no numbers drawn inside bars).

    segments: list of tuples/lists aligned with labels, each containing len(series_names) integer heights.
    """
    w, h = 720, 420
    pad_l, pad_r, pad_t, pad_b = 76, 36, 82, 62
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    cv = _Canvas(w, h, bg=(252, 252, 250))

    cv.text(w // 2, 16, title, color=(24, 24, 22), scale=2, align="center")
    # Legend row below title
    lx = pad_l + 40
    for si, sname in enumerate(series_names):
        col = _BAR_PALETTE[si % len(_BAR_PALETTE)]
        cv.rect(lx, 46, lx + 18, 62, col)
        cv.text(lx + 26, 47, sname, color=(24, 24, 22), scale=2, align="left")
        lx += 26 + len(sname) * 12 + 44

    top_val = int(y_max)
    # Major gridlines
    for yv in range(0, top_val + 1, y_step):
        yy = pad_t + plot_h - int(round((yv / top_val) * plot_h))
        cv.rect(pad_l, yy, w - pad_r, yy + (2 if yv == 0 else 1),
                (40, 40, 36) if yv == 0 else (206, 202, 194))
        cv.text(pad_l - 10, yy - 7, str(yv), color=(70, 68, 62), scale=2, align="right")

    # Fine dashed ticks every 5 units so every segment boundary is unambiguously readable
    for yv in range(5, top_val, 5):
        if yv % y_step == 0:
            continue
        yy = pad_t + plot_h - int(round((yv / top_val) * plot_h))
        is_10 = (yv % 10 == 0)
        cv.rect(pad_l - (6 if is_10 else 3), yy, pad_l, yy + 1, (110, 106, 98) if is_10 else (180, 176, 168))
        if is_10:
            for xx in range(pad_l, w - pad_r, 8):
                cv.rect(xx, yy, min(xx + 4, w - pad_r), yy + 1, (226, 222, 214))

    cv.rect(pad_l, pad_t, pad_l + 2, pad_t + plot_h + 1, (40, 40, 36))

    n = len(labels)
    slot_w = plot_w / max(1, n)
    bar_w = int(slot_w * 0.56)
    for i, (lbl, segs) in enumerate(zip(labels, segments)):
        cx = int(pad_l + (i + 0.5) * slot_w)
        x0 = cx - bar_w // 2
        x1 = x0 + bar_w
        cum = 0
        for si, val in enumerate(segs):
            if val <= 0:
                continue
            y_bot = pad_t + plot_h - int(round((cum / top_val) * plot_h))
            cum += int(val)
            y_top = pad_t + plot_h - int(round((cum / top_val) * plot_h))
            col = _BAR_PALETTE[si % len(_BAR_PALETTE)]
            cv.rect(x0, y_top, x1, y_bot, col)
            # Crisp 2px separator border between segments
            cv.rect(x0, y_top, x1, min(y_top + 2, y_bot), (252, 252, 250))
        cv.text(cx, pad_t + plot_h + 16, lbl, color=(24, 24, 22), scale=2, align="center")

    return cv.to_data_url()


def render_color_grid_png(grid, *, cell_px=48, title="GREEN S TO RED G") -> str:
    """Render a grid PNG: '#' wall (dark), 'S' start (green), 'G' goal (red), 'W' slow/mud (amber), '.' open (white)."""
    rows = len(grid)
    cols = len(grid[0])
    pad = 24
    w = cols * cell_px + 2 * pad
    h = rows * cell_px + 2 * pad + 28
    cv = _Canvas(w, h, bg=(248, 247, 243))
    cv.text(w // 2, 10, title, color=(40, 40, 36), scale=2, align="center")
    colors = {
        "#": (30, 41, 59),     # wall
        ".": (255, 255, 255),  # free (cost 1)
        "W": (245, 158, 11),   # weighted mud/slow (cost 3)
        "S": (22, 163, 74),    # start
        "G": (220, 38, 38),    # goal
    }
    oy = pad + 18
    border = 4 if cell_px >= 64 else 2
    gscale = 4 if cell_px >= 64 else (2 if cell_px >= 28 else 1)
    gy_off = (7 * gscale) // 2
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            x0 = pad + c * cell_px
            y0 = oy + r * cell_px
            cv.rect(x0, y0, x0 + cell_px, y0 + cell_px, colors.get(ch, (255, 255, 255)))
            cv.rect(x0, y0, x0 + cell_px, y0 + border, (100, 116, 139) if border >= 4 else (203, 213, 225))
            cv.rect(x0, y0, x0 + border, y0 + cell_px, (100, 116, 139) if border >= 4 else (203, 213, 225))
            if ch in ("S", "G"):
                cv.text(x0 + cell_px // 2, y0 + cell_px // 2 - gy_off, ch, color=(255, 255, 255), scale=gscale, align="center")
            elif ch == "W":
                cv.text(x0 + cell_px // 2, y0 + cell_px // 2 - gy_off, "3", color=(120, 53, 15), scale=gscale, align="center")
    cv.rect(pad, oy + rows * cell_px - border, pad + cols * cell_px, oy + rows * cell_px, (71, 85, 105))
    cv.rect(pad + cols * cell_px - border, oy, pad + cols * cell_px, oy + rows * cell_px, (71, 85, 105))
    return cv.to_data_url()


_ARC_PALETTE = {
    0: (15, 23, 42),      # black / dark slate background
    1: (37, 99, 235),     # blue
    2: (220, 38, 38),     # red
    3: (22, 163, 74),     # green
    4: (234, 179, 8),     # yellow
    5: (147, 51, 234),    # purple
    6: (6, 182, 212),     # cyan
    7: (249, 115, 22),    # orange
    8: (236, 72, 153),    # pink
    9: (148, 163, 184),   # gray
}

_ARC_COLOR_NAMES = {
    0: "BLK", 1: "BLU", 2: "RED", 3: "GRN", 4: "YEL",
    5: "PRP", 6: "CYN", 7: "ORG", 8: "PNK", 9: "GRY",
}


def render_arc_puzzle_png(examples, test_in, *, cell_px=34, title="INFER RULE: FIND TEST OUTPUT") -> str:
    """Render an ARC-style visual puzzle (training input->output pairs + test input) as a crisp PNG."""
    n_ex = len(examples)
    max_r = max([len(test_in)] + [len(g) for pair in examples for g in pair])
    max_c = max([len(test_in[0])] + [len(g[0]) for pair in examples for g in pair])
    grid_w = max_c * cell_px
    grid_h = max_r * cell_px
    pad = 26
    gap_arrow = 44
    row_h = grid_h + 34
    legend_h = 34
    header_h = 40
    total_w = max(560, 2 * pad + 2 * grid_w + gap_arrow)
    total_h = header_h + legend_h + (n_ex + 1) * row_h + pad
    cv = _Canvas(total_w, total_h, bg=(248, 247, 243))
    cv.text(total_w // 2, 12, title, color=(24, 24, 22), scale=2, align="center")

    used = sorted({v for pair in examples for g in pair for row in g for v in row} |
                  {v for row in test_in for v in row})
    # Draw compact color legend strip
    ly = header_h
    slot = max(58, (total_w - 2 * pad) // max(1, len(used)))
    lx0 = (total_w - slot * len(used)) // 2
    for i, cidx in enumerate(used):
        sx = lx0 + i * slot
        cv.rect(sx, ly, sx + 18, ly + 18, _ARC_PALETTE.get(cidx, (128, 128, 128)))
        cv.rect(sx, ly, sx + 18, ly + 1, (71, 85, 105))
        cv.rect(sx, ly + 17, sx + 18, ly + 18, (71, 85, 105))
        lbl = f"{cidx}:{_ARC_COLOR_NAMES.get(cidx, str(cidx))}"
        cv.text(sx + 22, ly + 5, lbl, color=(30, 41, 59), scale=1, align="left")

    def draw_grid(x0, y0, g, label):
        cv.text(x0 + (len(g[0]) * cell_px) // 2, y0 - 15, label, color=(51, 65, 85), scale=1, align="center")
        rows = len(g)
        cols = len(g[0])
        for rr, row in enumerate(g):
            for cc, val in enumerate(row):
                cx0 = x0 + cc * cell_px
                cy0 = y0 + rr * cell_px
                cv.rect(cx0, cy0, cx0 + cell_px, cy0 + cell_px, _ARC_PALETTE.get(val, (15, 23, 42)))
                cv.rect(cx0, cy0, cx0 + cell_px, cy0 + 2, (100, 116, 139))
                cv.rect(cx0, cy0, cx0 + 2, cy0 + cell_px, (100, 116, 139))
        cv.rect(x0, y0 + rows * cell_px - 2, x0 + cols * cell_px, y0 + rows * cell_px, (30, 41, 59))
        cv.rect(x0 + cols * cell_px - 2, y0, x0 + cols * cell_px, y0 + rows * cell_px, (30, 41, 59))

    content_x = (total_w - (2 * grid_w + gap_arrow)) // 2
    for idx, (inp, out) in enumerate(examples):
        y0 = header_h + legend_h + idx * row_h + 22
        draw_grid(content_x, y0, inp, f"EX{idx + 1} IN")
        # Crisp arrow between input and output
        ax0 = content_x + grid_w + 10
        ay = y0 + grid_h // 2
        cv.rect(ax0, ay - 2, ax0 + gap_arrow - 24, ay + 2, (13, 148, 136))
        cv.rect(ax0 + gap_arrow - 24, ay - 6, ax0 + gap_arrow - 18, ay + 6, (13, 148, 136))
        cv.rect(ax0 + gap_arrow - 18, ay - 3, ax0 + gap_arrow - 13, ay + 3, (13, 148, 136))
        draw_grid(content_x + grid_w + gap_arrow, y0, out, f"EX{idx + 1} OUT")

    ty0 = header_h + legend_h + n_ex * row_h + 22
    draw_grid(content_x, ty0, test_in, "TEST IN")
    ax0 = content_x + grid_w + 10
    ay = ty0 + grid_h // 2
    cv.rect(ax0, ay - 2, ax0 + gap_arrow - 24, ay + 2, (217, 119, 6))
    cv.rect(ax0 + gap_arrow - 24, ay - 6, ax0 + gap_arrow - 18, ay + 6, (217, 119, 6))
    cv.rect(ax0 + gap_arrow - 18, ay - 3, ax0 + gap_arrow - 13, ay + 3, (217, 119, 6))
    qx0 = content_x + grid_w + gap_arrow
    cv.rect(qx0, ty0, qx0 + grid_w, ty0 + grid_h, (241, 245, 249))
    cv.rect(qx0, ty0, qx0 + grid_w, ty0 + 3, (217, 119, 6))
    cv.rect(qx0, ty0 + grid_h - 3, qx0 + grid_w, ty0 + grid_h, (217, 119, 6))
    cv.rect(qx0, ty0, qx0 + 3, ty0 + grid_h, (217, 119, 6))
    cv.rect(qx0 + grid_w - 3, ty0, qx0 + grid_w, ty0 + grid_h, (217, 119, 6))
    cv.text(qx0 + grid_w // 2, ty0 + grid_h // 2 - 14, "OUTPUT", color=(180, 83, 9), scale=2, align="center")
    return cv.to_data_url()


def _fill_polygon(cv: _Canvas, pts, color):
    """Integer scanline polygon fill on _Canvas."""
    if len(pts) < 3:
        return
    ys = [p[1] for p in pts]
    y_min = max(0, int(min(ys)))
    y_max = min(cv.h - 1, int(max(ys)))
    n = len(pts)
    for y in range(y_min, y_max + 1):
        xs = []
        yf = y + 0.5
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            if (y1 <= yf < y2) or (y2 <= yf < y1):
                xs.append(x1 + (yf - y1) * (x2 - x1) / (y2 - y1))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            cv.rect(int(round(xs[k])), y, int(round(xs[k + 1])) + 1, y + 1, color)


def _draw_line(cv: _Canvas, x0, y0, x1, y1, color, thickness=2):
    """Crisp thick line primitive."""
    dx = x1 - x0
    dy = y1 - y0
    steps = max(1, int(max(abs(dx), abs(dy))))
    r = max(1, thickness // 2)
    for i in range(steps + 1):
        x = int(round(x0 + dx * i / steps))
        y = int(round(y0 + dy * i / steps))
        cv.rect(x - r, y - r, x + r + 1, y + r + 1, color)


def render_isometric_voxels_png(heights, *, title="3D VOXEL STACK") -> str:
    """Render an exact isometric 3D voxel stack from a 2D height grid heights[row][col] >= 0."""
    rows = len(heights)
    cols = len(heights[0])
    max_h = max(max(r) for r in heights)
    dx, dy, dz = 34, 18, 28
    w = (rows + cols) * dx + 140
    h = (rows + cols) * dy + max_h * dz + 130
    ox = rows * dx + 70
    oy = max_h * dz + 74
    cv = _Canvas(w, h, bg=(248, 247, 243))
    cv.text(w // 2, 14, title, color=(28, 28, 26), scale=2, align="center")

    def iso(r, c, z):
        return (ox + (c - r) * dx, oy + (c + r) * dy - z * dz)

    for r in range(rows):
        for c in range(cols):
            p0 = iso(r, c, 0)
            p1 = iso(r, c + 1, 0)
            p2 = iso(r + 1, c + 1, 0)
            p3 = iso(r + 1, c, 0)
            _fill_polygon(cv, [p0, p1, p2, p3], (236, 234, 228))
            for a, b in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
                _draw_line(cv, a[0], a[1], b[0], b[1], (175, 172, 165), thickness=1)

    layer_colors = (
        ((96, 165, 250), (59, 130, 246), (37, 99, 235)),
        ((52, 211, 153), (16, 185, 129), (5, 150, 105)),
        ((251, 191, 36), (245, 158, 11), (217, 119, 6)),
        ((248, 113, 113), (239, 68, 68), (185, 28, 28)),
        ((192, 132, 252), (168, 85, 247), (126, 34, 206)),
    )
    outline = (24, 28, 36)
    for diag in range(rows + cols - 1):
        for r in range(rows):
            c = diag - r
            if not (0 <= c < cols):
                continue
            ht = heights[r][c]
            for z in range(ht):
                top_col, left_col, right_col = layer_colors[z % len(layer_colors)]
                t0 = iso(r, c, z + 1)
                t1 = iso(r, c + 1, z + 1)
                t2 = iso(r + 1, c + 1, z + 1)
                t3 = iso(r + 1, c, z + 1)
                b1 = iso(r, c + 1, z)
                b2 = iso(r + 1, c + 1, z)
                b3 = iso(r + 1, c, z)
                _fill_polygon(cv, [t3, t2, b2, b3], left_col)
                _fill_polygon(cv, [t2, t1, b1, b2], right_col)
                _fill_polygon(cv, [t0, t1, t2, t3], top_col)
                for a, b in ((t0, t1), (t1, t2), (t2, t3), (t3, t0),
                             (t3, b3), (t2, b2), (t1, b1), (b3, b2), (b2, b1)):
                    _draw_line(cv, a[0], a[1], b[0], b[1], outline, thickness=2)

    return cv.to_data_url()


def render_weighted_graph_png(nodes, edges, *, title="DIRECTED WEIGHTED GRAPH") -> str:
    """Render a crisp directed weighted graph PNG with arrowheads and weight badges."""
    import math
    w, h = 720, 480
    cv = _Canvas(w, h, bg=(252, 252, 250))
    cv.text(w // 2, 14, title, color=(24, 24, 22), scale=2, align="center")

    node_r = 24
    edge_cols = (
        (37, 99, 235),
        (13, 148, 136),
        (180, 83, 9),
        (124, 58, 237),
        (190, 18, 60),
    )
    edge_badges = []
    for ei, (u, v, wt) in enumerate(edges):
        _, x0, y0, _ = nodes[u]
        _, x1, y1, _ = nodes[v]
        dx, dy = x1 - x0, y1 - y0
        dist = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        sx, sy = x0 + ux * (node_r + 2), y0 + uy * (node_r + 2)
        ex, ey = x1 - ux * (node_r + 4), y1 - uy * (node_r + 4)
        col = edge_cols[ei % len(edge_cols)]
        _draw_line(cv, sx, sy, ex, ey, col, thickness=3)
        ah = 11.0
        px, py = -uy, ux
        a1 = (ex - ux * ah + px * 6, ey - uy * ah + py * 6)
        a2 = (ex - ux * ah - px * 6, ey - uy * ah - py * 6)
        _fill_polygon(cv, [(ex, ey), a1, a2], col)
        edge_badges.append((sx, sy, ex, ey, px, py, str(wt), col))

    role_fill = {"start": (22, 163, 74), "goal": (220, 38, 38), "mid": (30, 41, 59)}
    for lbl, x, y, role in nodes:
        fill = role_fill.get(role, (30, 41, 59))
        for dy_i in range(-node_r, node_r + 1):
            span = int(math.sqrt(max(0, node_r * node_r - dy_i * dy_i)))
            cv.rect(x - span, y + dy_i, x + span + 1, y + dy_i + 1, fill)
        cv.text(x, y - 7, lbl, color=(255, 255, 255), scale=2, align="center")

    # Place weight badges with maximum clearance from all node circles AND other badges (zero clipping!).
    placed = []
    for sx, sy, ex, ey, px, py, lbl, col in edge_badges:
        bw = len(lbl) * 12 + 10
        best_score = -1e9
        best_pos = (int(round((sx + ex) * 0.5)), int(round((sy + ey) * 0.5)))
        for t in (0.30, 0.70, 0.24, 0.76, 0.42, 0.58, 0.50):
            for side in (12.0, -12.0):
                cx = int(round(sx + (ex - sx) * t + px * side))
                cy = int(round(sy + (ey - sy) * t + py * side))
                if cx - bw // 2 < 6 or cx + bw // 2 > w - 6 or cy - 12 < 34 or cy + 12 > h - 6:
                    continue
                min_node_clr = min(
                    math.hypot(cx - nx, cy - ny) - (node_r + math.hypot(bw * 0.5, 10.0) * 0.55)
                    for _, nx, ny, _ in nodes
                )
                min_badge_clr = (
                    min(max(abs(cx - bx) - (bw + obw) * 0.5, abs(cy - by) - 22.0) for bx, by, obw in placed)
                    if placed else 100.0
                )
                score = min(min_node_clr, min_badge_clr)
                if score > best_score:
                    best_score = score
                    best_pos = (cx, cy)
        bx, by = best_pos
        placed.append((bx, by, bw))
        cv.rect(bx - bw // 2, by - 10, bx + bw // 2, by + 10, (255, 255, 255))
        cv.rect(bx - bw // 2, by - 10, bx + bw // 2, by - 8, col)
        cv.rect(bx - bw // 2, by + 8, bx + bw // 2, by + 10, col)
        cv.text(bx, by - 7, lbl, color=col, scale=2, align="center")

    return cv.to_data_url()
