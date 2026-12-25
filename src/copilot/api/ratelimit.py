"""A small in-memory sliding-window limiter (per process). Cheap protection for a single-worker demo, not a quota system."""
import threading
import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, clock=time.monotonic) -> None:
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str) -> int | None:
        """Record one event. Returns None when allowed, else the seconds until the oldest event leaves the window."""
        if self.limit <= 0:
            return None
        now = self._clock()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                return max(1, int(self.window_s - (now - q[0])) + 1)
            q.append(now)
            if len(self._hits) > 10_000:                       # forget idle keys so the dict cannot grow without bound
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window_s]:
                    self._hits.pop(k, None)
            return None

    def count(self, key: str) -> int:
        """Events currently in the window, without recording one."""
        now = self._clock()
        with self._lock:
            return sum(1 for t in self._hits.get(key, ()) if now - t < self.window_s)
