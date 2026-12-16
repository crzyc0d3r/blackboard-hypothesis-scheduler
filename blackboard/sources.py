"""Three independent specialists triggered by changes to the board."""
from .model import Action


def lexical(board, event):
    level, span, token = event.key
    if level == "evidence" and event.confidence > 0:
        yield Action("lexical", ("word", span, token), event.confidence, 1, (event,))


def compose(board, event):
    if event.key[0] != "word":
        return
    for other in board.level("word"):
        left, right = sorted((event, other), key=lambda h: h.key[1])
        if left.key[1][1] != right.key[1][0]:
            continue
        span = (left.key[1][0], right.key[1][1])
        label = left.key[2] + " " + right.key[2]
        yield Action("compose", ("phrase", span, label),
                     left.confidence * right.confidence, 2, (left, right))


def context(board, event):
    level, span, phrase = event.key
    # Synthetic context reliability for familiar collocations.
    reliability = {"pear tree": 0.95, "pair of": 0.98, "plane ticket": 0.96}
    if level == "phrase" and phrase in reliability:
        posterior = 1 - (1 - event.confidence) * (1 - reliability[phrase])
        yield Action("context", ("reading", span, phrase), posterior, 1, (event,))


SOURCES = (lexical, compose, context)
