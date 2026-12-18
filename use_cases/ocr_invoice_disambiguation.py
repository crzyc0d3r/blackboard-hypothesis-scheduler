"""Practical use case: noisy OCR invoice line-item disambiguation under action budgets."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import random
from typing import Any

from blackboard.control import Controller, score, uncertain_span
from blackboard.model import Action, Board, Hypothesis
from blackboard.sources import compose, lexical

from ._common import (
    deep_copy_data,
    greedy_decode_slots,
    make_extend_phrase_specialist,
    materialize_sequence,
    noisy_or,
    validate_finite_float,
    validate_identifier,
    validate_int,
    validate_lexicon,
    validate_phrase,
    validate_token_slots,
)

SLUG = "ocr_invoice_disambiguation"
TITLE = "Noisy OCR Invoice Line-Item Disambiguation"
SUMMARY = (
    "Recovers misread multi-token financial and shipping phrases from noisy OCR "
    "token lattices under compute budgets by retaining competing blackboard hypotheses."
)

_DEFAULT_INVOICE_LEXICON: dict[str, float] = {
    "net thirty": 0.95,
    "net sixty": 0.94,
    "net ninety": 0.94,
    "tax exempt": 0.96,
    "tax invoice": 0.94,
    "freight collect": 0.95,
    "freight prepaid": 0.94,
    "wire transfer": 0.96,
    "wire fee": 0.92,
    "credit memo": 0.95,
    "credit limit": 0.93,
    "purchase order": 0.96,
    "purchase request": 0.93,
    "due on receipt": 0.97,
    "due date": 0.93,
    "gross dock weight": 0.96,
    "gross margin": 0.93,
    "customs broker": 0.94,
    "bill of lading": 0.96,
    "packing slip": 0.94,
}

_DEFAULT_INVOICE_ITEMS: list[dict[str, Any]] = [
    {
        "field_id": "inv-payment-term",
        "token_slots": [
            {"met": 0.54, "net": 0.46, "wet": 0.14},
            {"thirty": 0.95, "thirsty": 0.58},
        ],
        "expected_phrase": "net thirty",
    },
    {
        "field_id": "inv-tax-status",
        "token_slots": [
            {"fax": 0.53, "tax": 0.47, "lax": 0.15},
            {"exempt": 0.94, "excerpt": 0.59},
        ],
        "expected_phrase": "tax exempt",
    },
    {
        "field_id": "inv-shipping-mode",
        "token_slots": [
            {"fright": 0.54, "freight": 0.46, "bright": 0.12},
            {"collect": 0.96, "correct": 0.61},
        ],
        "expected_phrase": "freight collect",
    },
    {
        "field_id": "inv-settlement",
        "token_slots": [
            {"hire": 0.53, "wire": 0.47, "tire": 0.14},
            {"transfer": 0.93, "transact": 0.57},
        ],
        "expected_phrase": "wire transfer",
    },
    {
        "field_id": "inv-adjustment",
        "token_slots": [
            {"edit": 0.54, "credit": 0.46, "audit": 0.18},
            {"memo": 0.95, "menu": 0.60},
        ],
        "expected_phrase": "credit memo",
    },
    {
        "field_id": "inv-due-terms",
        "token_slots": [
            {"clue": 0.53, "due": 0.47, "glue": 0.13},
            {"on": 0.94, "or": 0.58},
            {"receipt": 0.95, "repeat": 0.60},
        ],
        "expected_phrase": "due on receipt",
    },
    {
        "field_id": "inv-dock-weight",
        "token_slots": [
            {"cross": 0.52, "gross": 0.48, "grass": 0.11},
            {"dock": 0.93, "clock": 0.59},
            {"weight": 0.94, "height": 0.61},
        ],
        "expected_phrase": "gross dock weight",
    },
    {
        "field_id": "inv-po-control",
        "token_slots": [
            {"purchase": 0.89, "purpose": 0.21},
            {"order": 0.95, "older": 0.14},
        ],
        "expected_phrase": "purchase order",
    },
]


def get_default_invoice_lexicon() -> dict[str, float]:
    """Return a fresh isolated copy of the default invoice phrase lexicon."""
    return deep_copy_data(_DEFAULT_INVOICE_LEXICON)


def get_default_invoice_items() -> list[dict[str, Any]]:
    """Return a fresh isolated copy of the default OCR invoice field batch."""
    return deep_copy_data(_DEFAULT_INVOICE_ITEMS)


def generate_invoice_workload(n_items: int = 8, *, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate a seeded OCR invoice field batch of arbitrary size."""
    validate_int(n_items, "n_items", min_value=1, max_value=500)
    validate_int(seed, "seed")
    rng = random.Random(seed)
    templates = get_default_invoice_items()
    generated: list[dict[str, Any]] = []
    for idx in range(n_items):
        base = deep_copy_data(templates[idx % len(templates)])
        base["field_id"] = f"{base['field_id']}-{idx:03d}"
        perturbed_slots: list[dict[str, float]] = []
        for slot in base["token_slots"]:
            new_slot: dict[str, float] = {}
            for token, conf in slot.items():
                delta = rng.uniform(-0.015, 0.015)
                new_slot[token] = round(min(0.99, max(0.05, conf + delta)), 4)
            perturbed_slots.append(new_slot)
        base["token_slots"] = perturbed_slots
        generated.append(base)
    return generated


def _make_invoice_context_specialist(lexicon: dict[str, float]):
    table = dict(lexicon)

    def invoice_context(board: Board, event: Hypothesis):
        level, span, phrase = event.key
        if level == "phrase" and phrase in table:
            posterior = noisy_or(event.confidence, table[phrase])
            yield Action("invoice_context", ("reading", span, phrase), posterior, 1.0, (event,))

    return invoice_context


def _validate_invoice_items(items: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    raw_items = materialize_sequence(items, "items", allow_empty=False)
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise ValueError(f"items[{idx}] must be a mapping")
        if "field_id" not in item:
            raise ValueError(f"items[{idx}] missing required key 'field_id'")
        if "token_slots" not in item:
            raise ValueError(f"items[{idx}] missing required key 'token_slots'")
        field_id = validate_identifier(item["field_id"], f"items[{idx}].field_id")
        if field_id in seen_ids:
            raise ValueError(f"duplicate field_id {field_id!r}")
        seen_ids.add(field_id)
        slots = validate_token_slots(item["token_slots"], f"items[{idx}].token_slots", min_slots=2)
        expected = item.get("expected_phrase")
        if expected is not None:
            expected = validate_phrase(expected, f"items[{idx}].expected_phrase")
            if len(expected.split()) != len(slots):
                raise ValueError(
                    f"items[{idx}].expected_phrase token count must match token_slots length"
                )
        validated.append(
            {
                "field_id": field_id,
                "token_slots": slots,
                "expected_phrase": expected,
            }
        )
    return validated


def _run_blackboard_field(
    field: dict[str, Any],
    lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> tuple[Controller, tuple[int, int] | None, float, str, Hypothesis | None]:
    slots = field["token_slots"]
    n_slots = len(slots)
    extend_specialist = make_extend_phrase_specialist(max_span=n_slots, cost=2.0)
    context_specialist = _make_invoice_context_specialist(lexicon)
    sources = (lexical, compose, extend_specialist, context_specialist)

    controller = Controller(sources=sources)
    for slot_idx, candidates in enumerate(slots):
        for token, conf in candidates.items():
            controller.observe(slot_idx, token, conf)

    initial_focus = uncertain_span(controller.board)
    initial_ranked = controller.ranked()
    top_initial_score = (
        round(score(initial_ranked[0], initial_focus), 6) if initial_ranked else 0.0
    )

    stop_reason, reading = controller.run(budget, goal=(0, n_slots), threshold=threshold)
    return controller, initial_focus, top_initial_score, stop_reason, reading


def _run_blackboard_field_lean(
    field: dict[str, Any],
    lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> tuple[str, str | None, int]:
    slots = field["token_slots"]
    n_slots = len(slots)
    extend_specialist = make_extend_phrase_specialist(max_span=n_slots, cost=2.0)
    context_specialist = _make_invoice_context_specialist(lexicon)
    controller = Controller(sources=(lexical, compose, extend_specialist, context_specialist))
    for slot_idx, candidates in enumerate(slots):
        for token, conf in candidates.items():
            controller.observe(slot_idx, token, conf)
    stop_reason, reading = controller.run(budget, goal=(0, n_slots), threshold=threshold)
    phrase = reading.key[2] if isinstance(reading, Hypothesis) else None
    return stop_reason, phrase, len(controller.trace)


def _solve_blackboard_prevalidated(
    validated_items: list[dict[str, Any]],
    validated_lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> list[tuple[str, str, str | None, int]]:
    results: list[tuple[str, str, str | None, int]] = []
    for field in validated_items:
        stop_reason, phrase, actions = _run_blackboard_field_lean(
            field, validated_lexicon, budget, threshold
        )
        results.append((field["field_id"], stop_reason, phrase, actions))
    return results


def _solve_greedy_prevalidated(
    validated_items: list[dict[str, Any]],
    validated_lexicon: dict[str, float],
    threshold: float,
) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    for field in validated_items:
        greedy = greedy_decode_slots(field["token_slots"], validated_lexicon, threshold)
        results.append((field["field_id"], greedy["recognized"], greedy["phrase"]))
    return results


def solve_blackboard_batch(
    items: Iterable[Mapping[str, Any]],
    *,
    lexicon: Mapping[str, float] | None = None,
    budget: int = 12,
    threshold: float = 0.90,
) -> list[tuple[str, str, str | None, int]]:
    """Run only the BB1 blackboard decoder across a batch (validates inputs once)."""
    validate_int(budget, "budget", min_value=0)
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_lexicon = (
        get_default_invoice_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    validated_items = _validate_invoice_items(items)
    return _solve_blackboard_prevalidated(
        validated_items, validated_lexicon, budget, threshold_val
    )


def solve_greedy_batch(
    items: Iterable[Mapping[str, Any]],
    *,
    lexicon: Mapping[str, float] | None = None,
    threshold: float = 0.90,
) -> list[tuple[str, bool, str]]:
    """Run only the greedy top-1 baseline across a batch (validates inputs once)."""
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_lexicon = (
        get_default_invoice_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    validated_items = _validate_invoice_items(items)
    return _solve_greedy_prevalidated(validated_items, validated_lexicon, threshold_val)


def _decode_single_field(
    field: dict[str, Any],
    lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> dict[str, Any]:
    slots = field["token_slots"]
    n_slots = len(slots)
    controller, initial_focus, top_initial_score, stop_reason, reading = (
        _run_blackboard_field(field, lexicon, budget, threshold)
    )
    greedy = greedy_decode_slots(slots, lexicon, threshold)

    bb_phrase = reading.key[2] if isinstance(reading, Hypothesis) else None
    bb_conf = round(reading.confidence, 6) if isinstance(reading, Hypothesis) else 0.0
    expected = field["expected_phrase"]
    greedy_correct = (greedy["phrase"] == expected and greedy["recognized"]) if expected else None
    bb_correct = (bb_phrase == expected and stop_reason == "goal") if expected else None
    rescued = bool(expected and bb_correct and not greedy_correct)

    trace_preview: list[dict[str, Any]] = []
    for src, hyp, rating in controller.trace:
        trace_preview.append(
            {
                "source": src,
                "level": hyp.key[0],
                "span": list(hyp.key[1]),
                "label": hyp.key[2],
                "version": hyp.version,
                "confidence": round(hyp.confidence, 6),
                "priority_score": round(rating, 6),
            }
        )

    pending_remaining = len(controller.ranked())
    return {
        "field_id": field["field_id"],
        "n_slots": n_slots,
        "expected_phrase": expected,
        "initial_focus": list(initial_focus) if initial_focus is not None else None,
        "top_initial_priority": top_initial_score,
        "greedy_phrase": greedy["phrase"],
        "greedy_confidence": greedy["confidence"],
        "greedy_recognized": greedy["recognized"],
        "greedy_correct": greedy_correct,
        "blackboard_phrase": bb_phrase,
        "blackboard_confidence": bb_conf,
        "blackboard_stop_reason": stop_reason,
        "blackboard_correct": bb_correct,
        "rescued_from_greedy": rescued,
        "actions_executed": len(controller.trace),
        "pending_remaining": pending_remaining,
        "phrases_composed": len(controller.board.level("phrase")),
        "slot_candidates": deep_copy_data(slots),
        "trace": trace_preview,
    }


def run_use_case(
    items: Iterable[Mapping[str, Any]] | None = None,
    *,
    lexicon: Mapping[str, float] | None = None,
    budget: int = 12,
    threshold: float = 0.90,
    seed: int = 42,
) -> dict[str, Any]:
    """Disambiguate noisy OCR invoice line items using the BB1 blackboard scheduler.

    When ``items`` is ``None``, ``seed == 42`` runs the canonical default batch
    and any other integer ``seed`` generates a deterministically perturbed batch.
    """
    validate_int(budget, "budget", min_value=0)
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validate_int(seed, "seed")

    validated_lexicon = (
        get_default_invoice_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    if items is None:
        raw_default = (
            get_default_invoice_items()
            if seed == 42
            else generate_invoice_workload(len(_DEFAULT_INVOICE_ITEMS), seed=seed)
        )
        validated_items = _validate_invoice_items(raw_default)
    else:
        validated_items = _validate_invoice_items(items)

    field_results = [
        _decode_single_field(field, validated_lexicon, budget, threshold_val)
        for field in validated_items
    ]

    total_fields = len(field_results)
    resolved_fields = sum(1 for r in field_results if r["blackboard_stop_reason"] == "goal")
    evaluated_fields = sum(1 for r in field_results if r["expected_phrase"] is not None)
    greedy_exact = sum(1 for r in field_results if r["greedy_correct"] is True)
    bb_exact = sum(1 for r in field_results if r["blackboard_correct"] is True)
    rescued_fields = sum(1 for r in field_results if r["rescued_from_greedy"])
    total_actions = sum(r["actions_executed"] for r in field_results)
    budget_stops = sum(1 for r in field_results if r["blackboard_stop_reason"] == "budget")

    greedy_acc = round(greedy_exact / evaluated_fields, 4) if evaluated_fields else 0.0
    bb_acc = round(bb_exact / evaluated_fields, 4) if evaluated_fields else 0.0
    mean_actions = round(total_actions / total_fields, 4)
    budget_util = round(total_actions / (total_fields * budget), 4) if budget > 0 else 0.0

    metrics = {
        "total_fields": total_fields,
        "evaluated_fields": evaluated_fields,
        "resolved_fields": resolved_fields,
        "greedy_exact_matches": greedy_exact,
        "blackboard_exact_matches": bb_exact,
        "rescued_fields": rescued_fields,
        "greedy_accuracy": greedy_acc,
        "blackboard_accuracy": bb_acc,
        "accuracy_gain": round(bb_acc - greedy_acc, 4),
        "total_actions_executed": total_actions,
        "mean_actions_per_field": mean_actions,
        "budget_stops": budget_stops,
        "budget_utilization": budget_util,
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "budget": budget,
            "threshold": threshold_val,
            "seed": seed,
            "fields": field_results,
        },
    }
