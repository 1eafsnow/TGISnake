"""Map-aware ring-buffer index bookkeeping independent of torch."""
from collections import deque
from dataclasses import dataclass
import random


@dataclass
class MapSpan:
    round_index: int
    start: int
    stop: int
    terrain: object


class MapHistory:
    def __init__(self, capacity, max_maps=64, seed=42):
        if capacity < 1 or max_maps < 1:
            raise ValueError("Replay capacity and max_maps must be positive")
        self.capacity = capacity
        self.max_maps = max_maps
        self.total = 0
        self.spans = deque()
        self.rng = random.Random(seed)

    def append(self, round_index, count, terrain):
        if not 0 < count <= self.capacity:
            raise ValueError("Invalid transition count")
        if self.spans and self.spans[-1].round_index == round_index:
            span = self.spans[-1]
            if span.terrain is not terrain:
                raise ValueError("A round must always use the same terrain")
            span.stop += count
        else:
            self.spans.append(MapSpan(round_index, self.total, self.total + count, terrain))
        self.total += count
        oldest = max(0, self.total - self.capacity)
        while self.spans and self.spans[0].stop <= oldest:
            self.spans.popleft()
        if self.spans:
            self.spans[0].start = max(self.spans[0].start, oldest)
        while len(self.spans) > self.max_maps:
            self.spans.popleft()

    def choose(self):
        """Choose map weighted by retained transition count."""
        if not self.spans:
            raise RuntimeError("Cannot sample empty replay")
        weights = [s.stop - s.start for s in self.spans]
        return self.rng.choices(list(self.spans), weights=weights, k=1)[0]
