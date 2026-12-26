"""Per-block counters, kept by the runner in ``tipp.pipeline`` and read by the graph web plugin."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from tipp.ports import LATENCY_ALPHA

ERROR_LOG_INTERVAL_S = 10.0  # log a block's failing calls at most this often

type BlockState = Literal["idle", "running", "stopped", "failed"]


@dataclass(slots=True, eq=False)
class BlockStats:
    """Written only by the block's own thread; ``snapshot()`` may be called from any thread."""

    state: BlockState = "idle"
    started_at: float | None = None
    frames: int = 0  # on_frame() calls
    ticks: int = 0  # tick() calls
    triggers: int = 0  # on_trigger() calls
    ticks_skipped: int = 0  # tick periods skipped because the block fell behind
    busy_s: float = 0.0  # time spent in on_frame() and tick()
    proc_ms: float = 0.0  # moving average of one call
    proc_max_ms: float = 0.0  # since the last snapshot()
    errors: int = 0  # calls that raised
    last_error: str | None = None
    last_error_at: float | None = None
    _logged_at: float | None = None
    _unlogged: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, seconds: float) -> None:
        ms = seconds * 1000
        self.busy_s += seconds
        calls = self.frames + self.ticks + self.triggers
        self.proc_ms = ms if calls <= 1 else self.proc_ms + LATENCY_ALPHA * (ms - self.proc_ms)
        with self._lock:
            self.proc_max_ms = max(self.proc_max_ms, ms)

    def error(self, e: BaseException, owner: str, what: str, log: logging.Logger) -> None:
        now = time.monotonic()
        self.errors += 1
        self.last_error = f"{type(e).__name__}: {e}"
        self.last_error_at = now
        if self._logged_at is None or now - self._logged_at >= ERROR_LOG_INTERVAL_S:
            more = f" ({self._unlogged} more errors since the last report)" if self._unlogged else ""
            log.error("block %s failed in %s; it keeps running%s", owner, what, more, exc_info=e)
            self._logged_at, self._unlogged = now, 0
        else:
            self._unlogged += 1

    def snapshot(self) -> dict[str, Any]:
        """The counters, rounded. Resets ``proc_max_ms``."""
        with self._lock:
            peak, self.proc_max_ms = self.proc_max_ms, 0.0
        return {
            "state": self.state,
            "uptime_s": round(time.monotonic() - self.started_at, 1) if self.started_at is not None else None,
            "frames": self.frames,
            "ticks": self.ticks,
            "triggers": self.triggers,
            "ticks_skipped": self.ticks_skipped,
            "busy_s": round(self.busy_s, 4),
            "proc_ms": round(self.proc_ms, 3),
            "proc_max_ms": round(peak, 3),
            "errors": self.errors,
            "last_error": self.last_error,
        }
