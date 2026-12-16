"""Versioned, span-indexed evidence and derived hypotheses."""
from dataclasses import dataclass

Span = tuple[int, int]
Key = tuple[str, Span, str]


@dataclass(frozen=True)
class Hypothesis:
    key: Key
    version: int
    confidence: float
    supports: tuple["Hypothesis", ...] = ()

    @property
    def ref(self):
        return self.key, self.version


@dataclass(frozen=True)
class Action:
    source: str
    output: Key
    prediction: float
    cost: float
    supports: tuple[Hypothesis, ...]

    def __post_init__(self):
        if not self.cost > 0:
            raise ValueError("cost must be positive")

    @property
    def identity(self):
        return self.source, self.output, tuple(h.ref for h in self.supports)

    def enabled(self, board):
        return all(board.current(h) for h in self.supports)

    def apply(self, board):
        if not self.enabled(board):
            raise ValueError("superseded inputs")
        return board.post(self.output, self.prediction, self.supports)


class Board:
    def __init__(self):
        self.entries: dict[Key, Hypothesis] = {}

    def current(self, h):
        return (self.entries.get(h.key) is h and
                all(self.current(parent) for parent in h.supports))

    def post(self, key, confidence, supports=()):
        _, (start, end), _ = key
        if start < 0 or end <= start or not 0 <= confidence <= 1:
            raise ValueError("invalid span or confidence")
        old = self.entries.get(key)
        version = 1 if old is None else old.version + 1
        h = Hypothesis(key, version, confidence, supports)
        self.entries[key] = h
        return h

    def level(self, name):
        return [h for h in self.entries.values()
                if h.key[0] == name and self.current(h)]
