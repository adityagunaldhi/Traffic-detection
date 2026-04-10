# utils/sliding_window.py
import time
from collections import deque

class SlidingWindow:
    def __init__(self, duration_s=60):
        self.duration = duration_s
        self.window = deque()  # (timestamp, track_id)

    def add(self, track_id, timestamp=None):
        if timestamp is None:
            timestamp = time.time()
        self.window.append((timestamp, track_id))
        self._evict_old(timestamp)

    def _evict_old(self, now):
        while self.window and self.window[0][0] < now - self.duration:
            self.window.popleft()

    def unique_count(self, now=None):
        if now is None:
            now = time.time()
        self._evict_old(now)
        ids = {tid for (_, tid) in self.window}
        return len(ids)

    def ids_in_window(self, now=None):
        if now is None:
            now = time.time()
        self._evict_old(now)
        return {tid for (_, tid) in self.window}
