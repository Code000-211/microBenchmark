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
