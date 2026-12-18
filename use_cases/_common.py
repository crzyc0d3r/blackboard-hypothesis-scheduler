"""Shared validation, phrase-extension specialist, and fair baselines for use cases."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
import math
from typing import Any

from blackboard.control import score as blackboard_score
from blackboard.model import Action, Board, Hypothesis


def validate_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an exact integer (explicitly rejecting bools and floats)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    if not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return value


def validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate a finite numeric value (rejecting bool, NaN, Inf, and out-of-range)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if min_value is not None:
        if strict_min and numeric <= min_value:
            raise ValueError(f"{name} must be > {min_value}")
        if not strict_min and numeric < min_value:
            raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and numeric > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return numeric


def validate_identifier(value: Any, name: str) -> str:
    """Validate a non-empty, whitespace-trimmed identifier string."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace")
    return value


def validate_single_token(value: Any, name: str) -> str:
    """Validate a single non-empty token containing no whitespace."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if any(ch.isspace() for ch in value):
        raise ValueError(f"{name} must not contain whitespace")
    return value


def validate_phrase(value: Any, name: str) -> str:
    """Validate a canonical space-separated phrase string."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if " ".join(value.split()) != value:
        raise ValueError(f"{name} must use single spaces without leading or trailing whitespace")
    return value


def materialize_sequence(items: Any, name: str, *, allow_empty: bool = False) -> list[Any]:
    """Convert a non-string, non-mapping iterable (including generators) into a list."""
    if items is None or isinstance(items, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{name} must be a sequence or iterable of items")
    if not isinstance(items, Iterable):
        raise ValueError(f"{name} must be a sequence or iterable of items")
    materialized = list(items)
    if not allow_empty and not materialized:
        raise ValueError(f"{name} must not be empty")
    return materialized


def validate_token_slots(
    slots: Any,
    name: str,
    *,
    min_slots: int = 2,
) -> list[dict[str, float]]:
    """Validate and canonically copy a sequence of token-confidence dicts."""
    raw_slots = materialize_sequence(slots, name, allow_empty=False)
    if len(raw_slots) < min_slots:
        raise ValueError(f"{name} must contain at least {min_slots} slots")
    cleaned: list[dict[str, float]] = []
    for idx, slot in enumerate(raw_slots):
        if not isinstance(slot, Mapping):
            raise ValueError(f"{name}[{idx}] must be a mapping of token to confidence")
        if not slot:
            raise ValueError(f"{name}[{idx}] must not be empty")
        validated_entries: list[tuple[str, float]] = []
        seen_tokens: set[str] = set()
        for raw_token, raw_conf in slot.items():
            token = validate_single_token(raw_token, f"{name}[{idx}] token")
            if token in seen_tokens:
                raise ValueError(f"duplicate token {token!r} in {name}[{idx}]")
            seen_tokens.add(token)
            conf = validate_finite_float(
                raw_conf,
                f"{name}[{idx}][{token!r}] confidence",
                min_value=0.0,
                max_value=1.0,
            )
            validated_entries.append((token, conf))
        validated_entries.sort(key=lambda pair: (-pair[1], pair[0]))
        cleaned.append(dict(validated_entries))
    return cleaned


def validate_lexicon(lexicon: Any, name: str = "lexicon") -> dict[str, float]:
    """Validate and copy a phrase-to-reliability mapping."""
    if not isinstance(lexicon, Mapping):
        raise ValueError(f"{name} must be a mapping of phrase to reliability")
    if not lexicon:
        raise ValueError(f"{name} must not be empty")
    cleaned: dict[str, float] = {}
    for raw_phrase, raw_rel in lexicon.items():
        phrase = validate_phrase(raw_phrase, f"{name} phrase")
        rel = validate_finite_float(
            raw_rel,
            f"{name}[{phrase!r}] reliability",
            min_value=0.0,
            max_value=1.0,
        )
        cleaned[phrase] = rel
    return dict(sorted(cleaned.items()))


def noisy_or(confidence: float, reliability: float) -> float:
    """Combine phrase confidence p with context reliability r as 1 - (1 - p)(1 - r)."""
    return 1.0 - (1.0 - confidence) * (1.0 - reliability)


def make_extend_phrase_specialist(
    max_span: int,
    *,
    cost: float = 2.0,
    source_name: str = "extend",
    anchor_start: int | None = 0,
):
    """Build a left-to-right phrase-extension specialist for spans > 2 tokens."""
    validate_int(max_span, "max_span", min_value=2)
    validate_finite_float(cost, "cost", min_value=0.0, strict_min=True)
    validate_identifier(source_name, "source_name")
    if anchor_start is not None:
        validate_int(anchor_start, "anchor_start", min_value=0)

    def extend_phrase(board: Board, event: Hypothesis):
        level, span, label = event.key
        if level == "phrase":
            if anchor_start is not None and span[0] != anchor_start:
                return
            words = sorted(board.level("word"), key=lambda h: h.key)
            for right in words:
                r_start, r_end = right.key[1]
                if span[1] != r_start or (r_end - span[0]) > max_span:
                    continue
                out_span = (span[0], r_end)
                out_label = f"{label} {right.key[2]}"
                yield Action(
                    source_name,
                    ("phrase", out_span, out_label),
                    event.confidence * right.confidence,
                    cost,
                    (event, right),
                )
        elif level == "word":
            phrases = sorted(board.level("phrase"), key=lambda h: h.key)
            for left in phrases:
                l_start, l_end = left.key[1]
                if anchor_start is not None and l_start != anchor_start:
                    continue
                if l_end != span[0] or (span[1] - l_start) > max_span:
                    continue
                out_span = (l_start, span[1])
                out_label = f"{left.key[2]} {label}"
                yield Action(
                    source_name,
                    ("phrase", out_span, out_label),
                    left.confidence * event.confidence,
                    cost,
                    (left, event),
                )

    return extend_phrase


def greedy_decode_slots(
    slots: list[dict[str, float]],
    lexicon: Mapping[str, float],
    threshold: float,
) -> dict[str, Any]:
    """Fair top-1 greedy decoder matching lexical positive-evidence and lexicon scoring."""
    chosen_tokens: list[str] = []
    product_conf = 1.0
    for slot in slots:
        best_token, best_conf = min(slot.items(), key=lambda pair: (-pair[1], pair[0]))
        chosen_tokens.append(best_token)
        product_conf *= best_conf
    phrase = " ".join(chosen_tokens)
    in_lexicon = phrase in lexicon
    if product_conf <= 0.0:
        confidence = 0.0
        recognized = False
    else:
        confidence = noisy_or(product_conf, lexicon[phrase]) if in_lexicon else product_conf
        recognized = bool(in_lexicon and confidence >= threshold)
    return {
        "phrase": phrase,
        "base_confidence": round(product_conf, 6),
        "confidence": round(confidence, 6),
        "in_lexicon": in_lexicon,
        "recognized": recognized,
    }


class _AblationBlackboardRunner:
    """Shared base for blackboard control-policy ablations using identical Board & sources."""

    def __init__(self, sources: tuple[Any, ...]):
        self.board = Board()
        self.sources = sources
        self.pending: dict[Any, Action] = {}
        self.fired: set[Any] = set()
        self.trace: list[tuple[str, Hypothesis]] = []

    def observe(self, index: int, token: str, confidence: float) -> Hypothesis:
        item = self.board.post(("evidence", (index, index + 1), token), confidence)
        self.trigger(item)
        return item

    def trigger(self, event: Hypothesis) -> None:
        if not self.board.current(event):
            return
        for specialist in self.sources:
            for action in specialist(self.board, event):
                if action.identity not in self.fired:
                    self.pending.setdefault(action.identity, action)

    def _ordered_enabled(self) -> list[Action]:
        self.pending = {
            key: act for key, act in self.pending.items() if act.enabled(self.board)
        }
        return list(self.pending.values())

    def step(self) -> Hypothesis | None:
        choices = self._ordered_enabled()
        if not choices:
            return None
        action = choices[0]
        self.pending.pop(action.identity)
        self.fired.add(action.identity)
        result = action.apply(self.board)
        self.trace.append((action.source, result))
        self.trigger(result)
        return result

    def run(
        self,
        budget: int,
        goal: tuple[int, int] = (0, 2),
        threshold: float = 0.9,
    ) -> tuple[str, Hypothesis | None]:
        if budget < 0:
            raise ValueError("negative budget")
        for i in range(budget + 1):
            readings = [
                h for h in self.board.level("reading")
                if h.key[1] == goal and h.confidence >= threshold
            ]
            if readings:
                return "goal", max(readings, key=lambda h: (h.confidence, h.key))
            if i == budget:
                return ("budget" if self._ordered_enabled() else "exhausted"), None
            if self.step() is None:
                return "exhausted", None
        return "exhausted", None


class FIFOBlackboardRunner(_AblationBlackboardRunner):
    """Unfocused FIFO ablation: executes enabled actions in arrival order."""


class UnfocusedBestFirstRunner(_AblationBlackboardRunner):
    """Best-first ablation without uncertain_span focus: ranks via score(action, None)."""

    def _ordered_enabled(self) -> list[Action]:
        enabled = super()._ordered_enabled()
        return sorted(
            enabled,
            key=lambda act: (-blackboard_score(act, None), act.identity),
        )


def deep_copy_data(obj: Any) -> Any:
    """Return an isolated deep copy of nested data structures."""
    return copy.deepcopy(obj)
