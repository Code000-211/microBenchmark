"""Conservative streaming repetition / stuck-thinking loop guard.

Watches streamed `content` and `reasoning_content` deltas incrementally in O(1)
amortized time and aborts runaway degenerate repetition loops cleanly before
they burn a 128k-token budget.
"""


class LoopGuard:
    """Detect degenerate verbatim repetition loops in streamed LLM outputs.

    Thresholds are deliberately conservative so legitimate long chain-of-thought
    reasoning or repetitive code tables never false-positive, while stuck loops
    abort within seconds.
    """

    def __init__(
        self,
        *,
        window_chars: int = 4096,
        min_block_repeats: int = 8,
        min_line_repeats: int = 16,
        char_run_limit: int = 2048,
    ):
        self.window_chars = window_chars
        self.min_block_repeats = min_block_repeats
        self.min_line_repeats = min_line_repeats
        self.char_run_limit = char_run_limit
        self._buf = ""
        self._since_check = 0
        self._total_chars = 0
        self.triggered_reason: str | None = None

    def feed(self, chunk: str) -> str | None:
        """Append streamed text; return trigger reason string if a loop is detected."""
        if self.triggered_reason is not None:
            return self.triggered_reason
        if not chunk:
            return None
        self._buf += chunk
        self._total_chars += len(chunk)
        self._since_check += len(chunk)
        if len(self._buf) > self.window_chars * 2:
            self._buf = self._buf[-self.window_chars:]
        # Only scan every ~128 new characters for negligible overhead.
        if self._since_check < 128:
            return None
        self._since_check = 0
        tail = self._buf[-self.window_chars:]
        reason = self._detect(tail)
        if reason is not None:
            self.triggered_reason = reason
        return reason

    def _detect(self, tail: str) -> str | None:
        n = len(tail)
        if n < 256:
            return None

        # 1. Very long periodic short-pattern run (period 1..16 repeated >= char_run_limit chars).
        if n >= self.char_run_limit:
            probe = tail[-self.char_run_limit:]
            for period in (1, 2, 3, 4, 6, 8, 12, 16):
                unit = probe[-period:]
                if unit * (len(probe) // period) == probe[-(len(probe) // period) * period:]:
                    return f"periodic_char_loop_p{period}"

        # 2. Exact consecutive tail block repetitions: find smallest period P in [24..400]
        #    whose tail repeats >= min_block_repeats times consecutively.
        max_p = min(400, n // self.min_block_repeats)
        if max_p >= 24:
            # Anchor on last 24 chars and look backward for occurrences.
            anchor = tail[-24:]
            search_end = n - 24
            pos = tail.rfind(anchor, 0, search_end)
            checked = 0
            while pos != -1 and checked < 12:
                period = search_end - pos
                if 24 <= period <= max_p:
                    need = period * self.min_block_repeats
                    if need <= n:
                        block = tail[-period:]
                        if block.strip() and tail[-need:] == block * self.min_block_repeats:
                            return f"consecutive_block_loop_p{period}x{self.min_block_repeats}"
                pos = tail.rfind(anchor, 0, pos)
                checked += 1

        # 3. High-frequency identical non-trivial line/sentence repetition in trailing window.
        #    Require >= 40 chars and >= 20 alnum chars so comment dividers (`// ----`) and short JSON lines never false-positive.
        lines = [
            ln.strip() for ln in tail.splitlines()
            if len(ln.strip()) >= 40 and sum(ch.isalnum() for ch in ln) >= 20
        ]
        if len(lines) >= self.min_line_repeats:
            counts = {}
            for ln in lines:
                counts[ln] = counts.get(ln, 0) + 1
                if counts[ln] >= self.min_line_repeats:
                    return f"repeated_line_loop_x{counts[ln]}"

        # 4. Sliding n-gram density for no-newline prose loops (64-char shingles every 32 chars).
        if n >= 2048:
            shingles = {}
            for off in range(0, n - 64, 32):
                sh = tail[off:off + 64]
                if not sh.strip() or sum(ch.isalnum() for ch in sh) < 20:
                    continue
                c = shingles.get(sh, 0) + 1
                shingles[sh] = c
                if c >= self.min_line_repeats:
                    return f"shingle_loop_x{c}"

        return None
