"""Port endpoints. The patchbay creates them; blocks get them by binding."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tipp.config import PortSpec
    from tipp.frame import Frame
    from tipp.patchbay import Patchbay

type PortKey = tuple[str, str]  # (pipeline, port id)

LATENCY_ALPHA = 0.2  # weight of each new sample in InputPort.latency_ms


class InputPort:
    """An input a block has bound. The patchbay calls ``put`` to deliver frames."""

    def __init__(
        self, pipeline: str, id: str, spec: PortSpec, wakeup: threading.Condition, maxsize: int = 2
    ) -> None:
        self.pipeline = pipeline
        self.id = id
        self.spec = spec
        self.received = 0
        self.dropped = 0  # frames pushed out of a full queue before the block took them
        self.latency_ms = 0.0  # moving average of how long frames wait in the queue
        self.latency_max_ms = 0.0  # longest wait since stats() last read it
        self._taken = 0
        self._wakeup = wakeup
        self._queue: deque[tuple[Frame, float]] = deque(maxlen=maxsize)  # drop-oldest

    @property
    def key(self) -> PortKey:
        return (self.pipeline, self.id)

    def put(self, frame: Frame) -> None:
        with self._wakeup:
            if len(self._queue) == self._queue.maxlen:
                self.dropped += 1
            self._queue.append((frame, time.monotonic()))
            self.received += 1
            self._wakeup.notify()

    def stats(self) -> dict[str, Any]:
        """Counters for monitoring. Reading resets ``latency_max_ms``."""
        with self._wakeup:
            out = {
                "received": self.received,
                "dropped": self.dropped,
                "latency_ms": round(self.latency_ms, 3),
                "latency_max_ms": round(self.latency_max_ms, 3),
            }
            self.latency_max_ms = 0.0
            return out

    # Called by the block's runner while holding the wakeup lock.
    def _pending(self) -> bool:
        return bool(self._queue)

    def _pop(self) -> Frame | None:
        if not self._queue:
            return None
        frame, put_at = self._queue.popleft()
        wait = (time.monotonic() - put_at) * 1000
        self.latency_ms = wait if self._taken == 0 else self.latency_ms + LATENCY_ALPHA * (wait - self.latency_ms)
        self._taken += 1
        self.latency_max_ms = max(self.latency_max_ms, wait)
        return frame


class OutputPort:
    """An output a block has bound. ``send`` hands frames to the patchbay."""

    def __init__(self, pipeline: str, id: str, spec: PortSpec, patchbay: Patchbay) -> None:
        self.pipeline = pipeline
        self.id = id
        self.spec = spec
        self.sent = 0
        self._patchbay = patchbay

    @property
    def key(self) -> PortKey:
        return (self.pipeline, self.id)

    def send(self, frame: Frame) -> None:
        self.sent += 1
        self._patchbay.send(self.key, frame)
