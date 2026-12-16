"""Opportunity selection with re-scoring and version checks."""
from .model import Board
from .sources import SOURCES


def uncertain_span(board):
    alternatives = {}
    for h in board.level("evidence"):
        alternatives.setdefault(h.key[1], []).append(h.confidence)
    margins = []
    for span, values in alternatives.items():
        if len(values) > 1:
            best, runner_up = sorted(values, reverse=True)[:2]
            margins.append((best - runner_up, span))
    return min(margins)[1] if margins else None


def score(action, focus):
    start, end = action.output[1]
    overlap = focus and start < focus[1] and focus[0] < end
    return action.prediction * (end - start) * (2 if overlap else 1) / action.cost


class Controller:
    def __init__(self, sources=SOURCES):
        self.board = Board()
        self.sources = sources
        self.pending = {}
        self.fired = set()
        self.trace = []
        self.focus = None

    def observe(self, index, token, confidence):
        item = self.board.post(("evidence", (index, index + 1), token), confidence)
        self.trigger(item)
        return item

    def trigger(self, event):
        if not self.board.current(event):
            return
        for specialist in self.sources:
            for action in specialist(self.board, event):
                if action.identity not in self.fired:
                    self.pending.setdefault(action.identity, action)

    def ranked(self):
        self.focus = uncertain_span(self.board)
        self.pending = {key: a for key, a in self.pending.items()
                        if a.enabled(self.board)}
        return sorted(self.pending.values(),
                      key=lambda a: (-score(a, self.focus), a.identity))

    def step(self):
        choices = self.ranked()
        if not choices:
            return None
        action = choices[0]
        self.pending.pop(action.identity)
        self.fired.add(action.identity)
        result = action.apply(self.board)
        self.trace.append((action.source, result, score(action, self.focus)))
        self.trigger(result)
        return result

    def run(self, budget, goal=(0, 2), threshold=0.9):
        if budget < 0:
            raise ValueError("negative budget")
        for i in range(budget + 1):
            readings = [h for h in self.board.level("reading")
                        if h.key[1] == goal and h.confidence >= threshold]
            if readings:
                return "goal", max(readings, key=lambda h: (h.confidence, h.key))
            if i == budget:
                return ("budget" if self.ranked() else "exhausted"), None
            if self.step() is None:
                return "exhausted", None
