"""Practical use case: budget-constrained voice command intent routing."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import random
from typing import Any

from blackboard.control import Controller, score, uncertain_span
from blackboard.model import Action, Board, Hypothesis
from blackboard.sources import compose, lexical

from ._common import (
    FIFOBlackboardRunner,
    UnfocusedBestFirstRunner,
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

SLUG = "voice_command_routing"
TITLE = "Budget-Constrained Voice Command Intent Routing"
SUMMARY = (
    "Routes ambiguous multi-slot voice commands under tight per-utterance compute "
    "budgets, comparing focus-guided blackboard control against greedy ASR, "
    "unfocused best-first, and FIFO scheduling."
)

_DEFAULT_INTENT_LEXICON: dict[str, float] = {
    "lock rear door": 0.96,
    "unlock rear door": 0.96,
    "mute cabin audio": 0.96,
    "boost cabin audio": 0.94,
    "check brake pressure": 0.97,
    "check tire pressure": 0.96,
    "pick aisle four": 0.97,
    "pick aisle two": 0.95,
    "hold cold freight": 0.96,
    "release cold freight": 0.95,
    "clear dock gate": 0.96,
    "close dock gate": 0.95,
    "log fault code": 0.96,
    "clear fault code": 0.95,
    "dim cabin lights": 0.95,
    "raise cabin lights": 0.94,
    "route backup link": 0.95,
    "pause belt line": 0.94,
}

_DEFAULT_INTENT_ROUTES: dict[str, str] = {
    "lock rear door": "BODY_LOCK_REAR",
    "unlock rear door": "BODY_UNLOCK_REAR",
    "mute cabin audio": "MEDIA_MUTE_CABIN",
    "boost cabin audio": "MEDIA_BOOST_CABIN",
    "check brake pressure": "DIAG_BRAKE_PRESSURE",
    "check tire pressure": "DIAG_TIRE_PRESSURE",
    "pick aisle four": "WMS_PICK_AISLE_04",
    "pick aisle two": "WMS_PICK_AISLE_02",
    "hold cold freight": "WMS_HOLD_COLD_FREIGHT",
    "release cold freight": "WMS_RELEASE_COLD_FREIGHT",
    "clear dock gate": "DOCK_CLEAR_GATE",
    "close dock gate": "DOCK_CLOSE_GATE",
    "log fault code": "DIAG_LOG_FAULT",
    "clear fault code": "DIAG_CLEAR_FAULT",
    "dim cabin lights": "CABIN_LIGHTS_DIM",
    "raise cabin lights": "CABIN_LIGHTS_RAISE",
    "route backup link": "NET_ROUTE_BACKUP",
    "pause belt line": "LINE_PAUSE_BELT",
}

_DEFAULT_UTTERANCES: list[dict[str, Any]] = [
    {
        "utterance_id": "cmd-lock-door",
        "token_slots": [
            {"log": 0.53, "lock": 0.47, "lot": 0.16},
            {"rear": 0.91, "near": 0.64, "hear": 0.18},
            {"door": 0.94, "four": 0.66, "more": 0.15},
        ],
        "expected_command": "lock rear door",
    },
    {
        "utterance_id": "cmd-mute-audio",
        "token_slots": [
            {"route": 0.54, "mute": 0.46, "root": 0.15},
            {"cabin": 0.92, "captain": 0.65, "carbon": 0.17},
            {"audio": 0.95, "auto": 0.67, "alto": 0.14},
        ],
        "expected_command": "mute cabin audio",
    },
    {
        "utterance_id": "cmd-brake-check",
        "token_slots": [
            {"check": 0.93, "deck": 0.66, "tech": 0.17},
            {"break": 0.54, "brake": 0.46, "bake": 0.14},
            {"pressure": 0.94, "pleasure": 0.65, "measure": 0.16},
        ],
        "expected_command": "check brake pressure",
    },
    {
        "utterance_id": "cmd-pick-aisle",
        "token_slots": [
            {"pick": 0.92, "pack": 0.65, "peak": 0.18},
            {"isle": 0.53, "aisle": 0.47, "oil": 0.15},
            {"four": 0.93, "for": 0.64, "floor": 0.16},
        ],
        "expected_command": "pick aisle four",
    },
    {
        "utterance_id": "cmd-hold-freight",
        "token_slots": [
            {"old": 0.54, "hold": 0.46, "fold": 0.15},
            {"cold": 0.91, "gold": 0.64, "called": 0.17},
            {"freight": 0.93, "fright": 0.66, "flight": 0.16},
        ],
        "expected_command": "hold cold freight",
    },
    {
        "utterance_id": "cmd-clear-dock",
        "token_slots": [
            {"near": 0.52, "clear": 0.48, "gear": 0.16},
            {"dock": 0.93, "dark": 0.65, "duck": 0.17},
            {"gate": 0.94, "date": 0.66, "rate": 0.16},
        ],
        "expected_command": "clear dock gate",
    },
    {
        "utterance_id": "cmd-log-fault",
        "token_slots": [
            {"lock": 0.54, "log": 0.46, "long": 0.15},
            {"fault": 0.92, "vault": 0.65, "salt": 0.18},
            {"code": 0.95, "cold": 0.67, "load": 0.15},
        ],
        "expected_command": "log fault code",
    },
    {
        "utterance_id": "cmd-dim-lights",
        "token_slots": [
            {"dim": 0.89, "gym": 0.60, "trim": 0.14},
            {"cabin": 0.91, "captain": 0.58, "carbon": 0.12},
            {"lights": 0.94, "flights": 0.61, "nights": 0.13},
        ],
        "expected_command": "dim cabin lights",
    },
]


def get_default_intent_lexicon() -> dict[str, float]:
    """Return a fresh isolated copy of the default voice intent reliability table."""
    return deep_copy_data(_DEFAULT_INTENT_LEXICON)


def get_default_utterances() -> list[dict[str, Any]]:
    """Return a fresh isolated copy of the default multi-slot voice command batch."""
    return deep_copy_data(_DEFAULT_UTTERANCES)


def generate_voice_workload(n_utterances: int = 8, *, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate a seeded voice command routing batch."""
    validate_int(n_utterances, "n_utterances", min_value=1, max_value=500)
    validate_int(seed, "seed")
    rng = random.Random(seed)
    templates = get_default_utterances()
    generated: list[dict[str, Any]] = []
    for idx in range(n_utterances):
        item = deep_copy_data(templates[idx % len(templates)])
        item["utterance_id"] = f"{item['utterance_id']}-{idx:03d}"
        perturbed: list[dict[str, float]] = []
        for slot in item["token_slots"]:
            new_slot: dict[str, float] = {}
            for token, conf in slot.items():
                delta = rng.uniform(-0.012, 0.012)
                new_slot[token] = round(min(0.99, max(0.05, conf + delta)), 4)
            perturbed.append(new_slot)
        item["token_slots"] = perturbed
        generated.append(item)
    return generated


def _make_intent_context_specialist(lexicon: dict[str, float]):
    table = dict(lexicon)

    def intent_context(board: Board, event: Hypothesis):
        level, span, command = event.key
        if level == "phrase" and command in table:
            posterior = noisy_or(event.confidence, table[command])
            yield Action("intent_context", ("reading", span, command), posterior, 1.5, (event,))

    return intent_context


def _validate_utterances(utterances: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    raw = materialize_sequence(utterances, "utterances", allow_empty=False)
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, utt in enumerate(raw):
        if not isinstance(utt, Mapping):
            raise ValueError(f"utterances[{idx}] must be a mapping")
        if "utterance_id" not in utt:
            raise ValueError(f"utterances[{idx}] missing required key 'utterance_id'")
        if "token_slots" not in utt:
            raise ValueError(f"utterances[{idx}] missing required key 'token_slots'")
        uid = validate_identifier(utt["utterance_id"], f"utterances[{idx}].utterance_id")
        if uid in seen_ids:
            raise ValueError(f"duplicate utterance_id {uid!r}")
        seen_ids.add(uid)
        slots = validate_token_slots(
            utt["token_slots"], f"utterances[{idx}].token_slots", min_slots=2
        )
        expected = utt.get("expected_command")
        if expected is not None:
            expected = validate_phrase(expected, f"utterances[{idx}].expected_command")
            if len(expected.split()) != len(slots):
                raise ValueError(
                    f"utterances[{idx}].expected_command token count must match token_slots length"
                )
        validated.append(
            {
                "utterance_id": uid,
                "token_slots": slots,
                "expected_command": expected,
            }
        )
    return validated


def _make_voice_sources(n_slots: int, lexicon: dict[str, float]) -> tuple[Any, ...]:
    extend_cmd = make_extend_phrase_specialist(max_span=n_slots, cost=2.0)
    intent_ctx = _make_intent_context_specialist(lexicon)
    return (lexical, compose, extend_cmd, intent_ctx)


def _run_blackboard_utterance(
    utterance: dict[str, Any],
    lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> tuple[Controller, tuple[int, int] | None, float, str, Hypothesis | None]:
    slots = utterance["token_slots"]
    n_slots = len(slots)
    sources = _make_voice_sources(n_slots, lexicon)
    controller = Controller(sources=sources)
    for slot_idx, candidates in enumerate(slots):
        for token, conf in candidates.items():
            controller.observe(slot_idx, token, conf)
    initial_focus = uncertain_span(controller.board)
    initial_ranked = controller.ranked()
    top_priority = round(score(initial_ranked[0], initial_focus), 6) if initial_ranked else 0.0
    bb_stop, bb_reading = controller.run(budget, goal=(0, n_slots), threshold=threshold)
    return controller, initial_focus, top_priority, bb_stop, bb_reading


def _run_ablation_utterance(
    runner_cls: type[FIFOBlackboardRunner] | type[UnfocusedBestFirstRunner],
    utterance: dict[str, Any],
    lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> tuple[Any, str, Hypothesis | None]:
    slots = utterance["token_slots"]
    n_slots = len(slots)
    sources = _make_voice_sources(n_slots, lexicon)
    runner = runner_cls(sources=sources)
    for slot_idx, candidates in enumerate(slots):
        for token, conf in candidates.items():
            runner.observe(slot_idx, token, conf)
    stop, reading = runner.run(budget, goal=(0, n_slots), threshold=threshold)
    return runner, stop, reading


def _run_blackboard_utterance_lean(
    utterance: dict[str, Any],
    lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> tuple[str, str | None, int]:
    slots = utterance["token_slots"]
    n_slots = len(slots)
    sources = _make_voice_sources(n_slots, lexicon)
    controller = Controller(sources=sources)
    for slot_idx, candidates in enumerate(slots):
        for token, conf in candidates.items():
            controller.observe(slot_idx, token, conf)
    bb_stop, bb_reading = controller.run(budget, goal=(0, n_slots), threshold=threshold)
    cmd = bb_reading.key[2] if isinstance(bb_reading, Hypothesis) else None
    return bb_stop, cmd, len(controller.trace)


def _solve_blackboard_prevalidated(
    validated_utterances: list[dict[str, Any]],
    validated_lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> list[tuple[str, str, str | None, int]]:
    results: list[tuple[str, str, str | None, int]] = []
    for utt in validated_utterances:
        stop, cmd, actions = _run_blackboard_utterance_lean(
            utt, validated_lexicon, budget, threshold
        )
        results.append((utt["utterance_id"], stop, cmd, actions))
    return results


def _solve_unfocused_prevalidated(
    validated_utterances: list[dict[str, Any]],
    validated_lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> list[tuple[str, str, str | None, int]]:
    results: list[tuple[str, str, str | None, int]] = []
    for utt in validated_utterances:
        runner, stop, reading = _run_ablation_utterance(
            UnfocusedBestFirstRunner, utt, validated_lexicon, budget, threshold
        )
        cmd = reading.key[2] if isinstance(reading, Hypothesis) else None
        results.append((utt["utterance_id"], stop, cmd, len(runner.trace)))
    return results


def _solve_fifo_prevalidated(
    validated_utterances: list[dict[str, Any]],
    validated_lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> list[tuple[str, str, str | None, int]]:
    results: list[tuple[str, str, str | None, int]] = []
    for utt in validated_utterances:
        runner, stop, reading = _run_ablation_utterance(
            FIFOBlackboardRunner, utt, validated_lexicon, budget, threshold
        )
        cmd = reading.key[2] if isinstance(reading, Hypothesis) else None
        results.append((utt["utterance_id"], stop, cmd, len(runner.trace)))
    return results


def _solve_greedy_prevalidated(
    validated_utterances: list[dict[str, Any]],
    validated_lexicon: dict[str, float],
    threshold: float,
) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    for utt in validated_utterances:
        greedy = greedy_decode_slots(utt["token_slots"], validated_lexicon, threshold)
        results.append((utt["utterance_id"], greedy["recognized"], greedy["phrase"]))
    return results


def solve_blackboard_batch(
    utterances: Iterable[Mapping[str, Any]],
    *,
    lexicon: Mapping[str, float] | None = None,
    budget: int = 12,
    threshold: float = 0.90,
) -> list[tuple[str, str, str | None, int]]:
    """Run only the BB1 focus-guided voice router across a batch (validates inputs once)."""
    validate_int(budget, "budget", min_value=0)
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_lexicon = (
        get_default_intent_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    validated_utterances = _validate_utterances(utterances)
    return _solve_blackboard_prevalidated(
        validated_utterances, validated_lexicon, budget, threshold_val
    )


def solve_unfocused_batch(
    utterances: Iterable[Mapping[str, Any]],
    *,
    lexicon: Mapping[str, float] | None = None,
    budget: int = 12,
    threshold: float = 0.90,
) -> list[tuple[str, str, str | None, int]]:
    """Run only the unfocused best-first ablation across a batch (validates inputs once)."""
    validate_int(budget, "budget", min_value=0)
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_lexicon = (
        get_default_intent_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    validated_utterances = _validate_utterances(utterances)
    return _solve_unfocused_prevalidated(
        validated_utterances, validated_lexicon, budget, threshold_val
    )


def solve_fifo_batch(
    utterances: Iterable[Mapping[str, Any]],
    *,
    lexicon: Mapping[str, float] | None = None,
    budget: int = 12,
    threshold: float = 0.90,
) -> list[tuple[str, str, str | None, int]]:
    """Run only the unfocused FIFO ablation across a batch (validates inputs once)."""
    validate_int(budget, "budget", min_value=0)
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_lexicon = (
        get_default_intent_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    validated_utterances = _validate_utterances(utterances)
    return _solve_fifo_prevalidated(
        validated_utterances, validated_lexicon, budget, threshold_val
    )


def solve_greedy_batch(
    utterances: Iterable[Mapping[str, Any]],
    *,
    lexicon: Mapping[str, float] | None = None,
    threshold: float = 0.90,
) -> list[tuple[str, bool, str]]:
    """Run only the greedy top-1 ASR baseline across a batch (validates inputs once)."""
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_lexicon = (
        get_default_intent_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    validated_utterances = _validate_utterances(utterances)
    return _solve_greedy_prevalidated(validated_utterances, validated_lexicon, threshold_val)


def _route_single_utterance(
    utterance: dict[str, Any],
    lexicon: dict[str, float],
    budget: int,
    threshold: float,
) -> dict[str, Any]:
    slots = utterance["token_slots"]
    n_slots = len(slots)
    controller, initial_focus, top_priority, bb_stop, bb_reading = (
        _run_blackboard_utterance(utterance, lexicon, budget, threshold)
    )
    unfocused, unfocused_stop, unfocused_reading = _run_ablation_utterance(
        UnfocusedBestFirstRunner, utterance, lexicon, budget, threshold
    )
    fifo, fifo_stop, fifo_reading = _run_ablation_utterance(
        FIFOBlackboardRunner, utterance, lexicon, budget, threshold
    )
    greedy = greedy_decode_slots(slots, lexicon, threshold)

    expected = utterance["expected_command"]
    bb_cmd = bb_reading.key[2] if isinstance(bb_reading, Hypothesis) else None
    bb_conf = round(bb_reading.confidence, 6) if isinstance(bb_reading, Hypothesis) else 0.0
    unf_cmd = unfocused_reading.key[2] if isinstance(unfocused_reading, Hypothesis) else None
    unf_conf = (
        round(unfocused_reading.confidence, 6)
        if isinstance(unfocused_reading, Hypothesis)
        else 0.0
    )
    fifo_cmd = fifo_reading.key[2] if isinstance(fifo_reading, Hypothesis) else None
    fifo_conf = round(fifo_reading.confidence, 6) if isinstance(fifo_reading, Hypothesis) else 0.0

    greedy_correct = (
        (greedy["phrase"] == expected and greedy["recognized"]) if expected else None
    )
    unf_correct = (unf_cmd == expected and unfocused_stop == "goal") if expected else None
    fifo_correct = (fifo_cmd == expected and fifo_stop == "goal") if expected else None
    bb_correct = (bb_cmd == expected and bb_stop == "goal") if expected else None

    routed_intent = (
        _DEFAULT_INTENT_ROUTES.get(bb_cmd, f"CUSTOM::{bb_cmd.upper().replace(' ', '_')}")
        if bb_cmd is not None
        else None
    )

    return {
        "utterance_id": utterance["utterance_id"],
        "n_slots": n_slots,
        "expected_command": expected,
        "initial_focus": list(initial_focus) if initial_focus is not None else None,
        "top_initial_priority": top_priority,
        "greedy_command": greedy["phrase"],
        "greedy_confidence": greedy["confidence"],
        "greedy_recognized": greedy["recognized"],
        "greedy_correct": greedy_correct,
        "unfocused_command": unf_cmd,
        "unfocused_confidence": unf_conf,
        "unfocused_stop_reason": unfocused_stop,
        "unfocused_actions": len(unfocused.trace),
        "unfocused_correct": unf_correct,
        "fifo_command": fifo_cmd,
        "fifo_confidence": fifo_conf,
        "fifo_stop_reason": fifo_stop,
        "fifo_actions": len(fifo.trace),
        "fifo_correct": fifo_correct,
        "blackboard_command": bb_cmd,
        "blackboard_confidence": bb_conf,
        "blackboard_stop_reason": bb_stop,
        "blackboard_actions": len(controller.trace),
        "blackboard_correct": bb_correct,
        "routed_intent": routed_intent,
        "rescued_over_greedy": bool(expected and bb_correct and not greedy_correct),
        "rescued_over_unfocused": bool(expected and bb_correct and not unf_correct),
        "rescued_over_fifo": bool(expected and bb_correct and not fifo_correct),
        "slot_candidates": deep_copy_data(slots),
    }


def run_use_case(
    utterances: Iterable[Mapping[str, Any]] | None = None,
    *,
    lexicon: Mapping[str, float] | None = None,
    budget: int = 12,
    threshold: float = 0.90,
    seed: int = 42,
) -> dict[str, Any]:
    """Route multi-slot voice commands under tight per-utterance action budgets.

    When ``utterances`` is ``None``, ``seed == 42`` runs the canonical default batch
    and any other integer ``seed`` generates a deterministically perturbed batch.
    """
    validate_int(budget, "budget", min_value=0)
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validate_int(seed, "seed")

    validated_lexicon = (
        get_default_intent_lexicon()
        if lexicon is None
        else validate_lexicon(lexicon, "lexicon")
    )
    if utterances is None:
        raw_default = (
            get_default_utterances()
            if seed == 42
            else generate_voice_workload(len(_DEFAULT_UTTERANCES), seed=seed)
        )
        validated_utterances = _validate_utterances(raw_default)
    else:
        validated_utterances = _validate_utterances(utterances)

    records = [
        _route_single_utterance(utt, validated_lexicon, budget, threshold_val)
        for utt in validated_utterances
    ]

    total = len(records)
    evaluated = sum(1 for r in records if r["expected_command"] is not None)
    greedy_exact = sum(1 for r in records if r["greedy_correct"] is True)

    unf_resolved = sum(1 for r in records if r["unfocused_stop_reason"] == "goal")
    unf_exact = sum(1 for r in records if r["unfocused_correct"] is True)
    unf_actions = sum(r["unfocused_actions"] for r in records)
    unf_budget_stops = sum(1 for r in records if r["unfocused_stop_reason"] == "budget")

    fifo_resolved = sum(1 for r in records if r["fifo_stop_reason"] == "goal")
    fifo_exact = sum(1 for r in records if r["fifo_correct"] is True)
    fifo_actions = sum(r["fifo_actions"] for r in records)
    fifo_budget_stops = sum(1 for r in records if r["fifo_stop_reason"] == "budget")

    bb_resolved = sum(1 for r in records if r["blackboard_stop_reason"] == "goal")
    bb_exact = sum(1 for r in records if r["blackboard_correct"] is True)
    bb_actions = sum(r["blackboard_actions"] for r in records)
    bb_budget_stops = sum(1 for r in records if r["blackboard_stop_reason"] == "budget")

    rescued_greedy = sum(1 for r in records if r["rescued_over_greedy"])
    rescued_unf = sum(1 for r in records if r["rescued_over_unfocused"])
    rescued_fifo = sum(1 for r in records if r["rescued_over_fifo"])

    greedy_acc = round(greedy_exact / evaluated, 4) if evaluated else 0.0
    unf_acc = round(unf_exact / evaluated, 4) if evaluated else 0.0
    fifo_acc = round(fifo_exact / evaluated, 4) if evaluated else 0.0
    bb_acc = round(bb_exact / evaluated, 4) if evaluated else 0.0

    action_savings_vs_unfocused_pct = (
        round((unf_actions - bb_actions) / unf_actions * 100.0, 2)
        if unf_actions > 0
        else 0.0
    )
    action_savings_vs_fifo_pct = (
        round((fifo_actions - bb_actions) / fifo_actions * 100.0, 2)
        if fifo_actions > 0
        else 0.0
    )

    metrics = {
        "total_utterances": total,
        "evaluated_utterances": evaluated,
        "greedy_exact_matches": greedy_exact,
        "greedy_accuracy": greedy_acc,
        "unfocused_resolved": unf_resolved,
        "unfocused_exact_matches": unf_exact,
        "unfocused_accuracy": unf_acc,
        "unfocused_total_actions": unf_actions,
        "unfocused_budget_stops": unf_budget_stops,
        "fifo_resolved": fifo_resolved,
        "fifo_exact_matches": fifo_exact,
        "fifo_accuracy": fifo_acc,
        "fifo_total_actions": fifo_actions,
        "fifo_budget_stops": fifo_budget_stops,
        "blackboard_resolved": bb_resolved,
        "blackboard_exact_matches": bb_exact,
        "blackboard_accuracy": bb_acc,
        "blackboard_total_actions": bb_actions,
        "blackboard_budget_stops": bb_budget_stops,
        "rescued_over_greedy": rescued_greedy,
        "rescued_over_unfocused": rescued_unf,
        "rescued_over_fifo": rescued_fifo,
        "mean_actions_blackboard": round(bb_actions / total, 4),
        "mean_actions_unfocused": round(unf_actions / total, 4),
        "mean_actions_fifo": round(fifo_actions / total, 4),
        "action_savings_vs_unfocused_pct": action_savings_vs_unfocused_pct,
        "action_savings_vs_fifo_pct": action_savings_vs_fifo_pct,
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
            "utterances": records,
        },
    }
