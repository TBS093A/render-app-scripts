"""Pure logic: log lines -> progress, and batching of log lines into events. No I/O, no clock reads."""

from __future__ import annotations

import re

from xgpu_agent.protocol import MAX_LOG_LINES_PER_EVENT, ProgressSpec


class ProgressParser:
    """Turns log lines into a non-decreasing progress value 0..1 following the assignment's spec.

    kind="frame": (frame - frame_start + 1) / (frame_end - frame_start + 1), e.g. Blender's ``Fra:N``.
    """

    def __init__(self, spec: ProgressSpec | None) -> None:
        self.spec = spec
        self.value: float | None = None
        self._regex = re.compile(spec.pattern) if spec else None

    def feed(self, line: str) -> float | None:
        """Returns the new progress when this line moved it forward, otherwise None."""
        if self._regex is None:
            return None
        match = self._regex.search(line)
        if not match:
            return None
        try:
            raw = match.group(1) if match.groups() else match.group(0)
            new = self._compute(raw)
        except (ValueError, TypeError, IndexError, ZeroDivisionError):
            return None
        if new is None:
            return None
        new = max(0.0, min(1.0, new))
        if self.value is not None and new <= self.value:
            return None
        self.value = new
        return new

    def _compute(self, raw: str) -> float | None:
        spec = self.spec
        assert spec is not None
        if spec.kind == "frame":
            if spec.frame_start is None or spec.frame_end is None:
                return None
            start, end = int(spec.frame_start), int(spec.frame_end)
            total = end - start + 1
            if total <= 0:
                return None
            return (int(raw) - start + 1) / total
        if spec.kind == "fraction":
            return float(raw)
        if spec.kind == "percent":
            return float(raw) / 100.0
        return None


class LogBatcher:
    """Collects log lines and decides when to flush them (every ``interval`` seconds).

    The caller passes ``now`` (monotonic seconds), so the class is deterministic in tests. The buffer is
    bounded: when the backend is unreachable for long, the oldest lines are dropped and counted.
    """

    def __init__(self, interval: float = 1.0, max_buffer: int = 5 * MAX_LOG_LINES_PER_EVENT) -> None:
        self.interval = interval
        self.max_buffer = max_buffer
        self._lines: list[str] = []
        self._dropped = 0
        self._last_flush: float | None = None
        self.progress: float | None = None  # latest unsent progress

    def add(self, line: str) -> None:
        self._lines.append(line.rstrip("\r\n"))
        overflow = len(self._lines) - self.max_buffer
        if overflow > 0:
            del self._lines[:overflow]
            self._dropped += overflow

    def set_progress(self, value: float) -> None:
        self.progress = value

    def has_data(self) -> bool:
        return bool(self._lines) or self.progress is not None or self._dropped > 0

    def due(self, now: float) -> bool:
        if not self.has_data():
            return False
        if self._last_flush is None or len(self._lines) >= MAX_LOG_LINES_PER_EVENT:
            return True
        return now - self._last_flush >= self.interval

    def take(self, now: float) -> tuple[list[str], float | None]:
        """Up to one event's worth of lines plus the pending progress; the rest stays buffered."""
        lines = self._lines[:MAX_LOG_LINES_PER_EVENT]
        del self._lines[:MAX_LOG_LINES_PER_EVENT]
        if self._dropped:
            lines = [f"[xgpu-agent] {self._dropped} log lines dropped"] + lines[: MAX_LOG_LINES_PER_EVENT - 1]
            self._dropped = 0
        progress, self.progress = self.progress, None
        self._last_flush = now
        return lines, progress

    def put_back(self, lines: list[str], progress: float | None) -> None:
        """Return a batch that could not be sent, so it goes out with the next one."""
        self._lines[:0] = lines
        if progress is not None and (self.progress is None or progress > self.progress):
            self.progress = progress
        overflow = len(self._lines) - self.max_buffer
        if overflow > 0:
            del self._lines[:overflow]
            self._dropped += overflow
