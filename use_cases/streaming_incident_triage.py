"""Practical use case: streaming incident triage with transitive hypothesis invalidation."""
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
    validate_single_token,
)

SLUG = "streaming_incident_triage"
TITLE = "Streaming Incident Triage with Transitive Hypothesis Revision"
SUMMARY = (
    "Incrementally updates multi-hop outage diagnoses as delayed telemetry arrives, "
    "transitively invalidating stale hypothesis chains and pruning superseded actions."
)

_DEFAULT_INCIDENT_PLAYBOOK: dict[str, float] = {
    "tls_fail gateway_502 pool_exhausted": 0.96,
    "origin_504 cache_miss redis_evict": 0.96,
    "cert_expired auth_503": 0.96,
    "ddos_surge auth_503": 0.88,
    "bad_schema queue_lag deser_crash": 0.96,
    "read_timeout disk_full replica_lag": 0.96,
    "dns_drift api_503 db_failover": 0.95,
    "bgp_flap edge_502 origin_reset": 0.95,
    "token_revoked auth_401 session_drop": 0.95,
    "gc_pause broker_stall consumer_lag": 0.94,
    "deadlock tx_abort checkout_500": 0.95,
    "quota_hit gateway_429 retry_drop": 0.94,
}

_DEFAULT_INCIDENTS: list[dict[str, Any]] = [
    {
        "incident_id": "inc-tls-pool-cascade",
        "n_hops": 3,
        "initial_budget": 6,
        "followup_budget": 18,
        "initial_observations": [
            {"slot": 0, "token": "dns_spike", "confidence": 0.56},
            {"slot": 0, "token": "tls_fail", "confidence": 0.44},
            {"slot": 1, "token": "gateway_502", "confidence": 0.91},
            {"slot": 1, "token": "rate_limit", "confidence": 0.58},
            {"slot": 2, "token": "pool_exhausted", "confidence": 0.94},
        ],
        "revisions": [
            {"slot": 0, "token": "dns_spike", "confidence": 0.52},
            {"slot": 0, "token": "tls_fail", "confidence": 0.48},
        ],
        "expected_root_cause": "tls_fail gateway_502 pool_exhausted",
    },
    {
        "incident_id": "inc-cache-stampede",
        "n_hops": 3,
        "initial_budget": 14,
        "followup_budget": 16,
        "initial_observations": [
            {"slot": 0, "token": "origin_504", "confidence": 0.88},
            {"slot": 1, "token": "worker_oom", "confidence": 0.53},
            {"slot": 1, "token": "cache_miss", "confidence": 0.47},
            {"slot": 2, "token": "redis_evict", "confidence": 0.93},
        ],
        "revisions": [
            {"slot": 1, "token": "worker_oom", "confidence": 0.28},
            {"slot": 1, "token": "cache_miss", "confidence": 0.84},
        ],
        "expected_root_cause": "origin_504 cache_miss redis_evict",
    },
    {
        "incident_id": "inc-auth-cert-expiry",
        "n_hops": 2,
        "initial_budget": 10,
        "followup_budget": 14,
        "initial_observations": [
            {"slot": 0, "token": "ddos_surge", "confidence": 0.62},
            {"slot": 0, "token": "cert_expired", "confidence": 0.44},
            {"slot": 1, "token": "auth_503", "confidence": 0.92},
        ],
        "revisions": [
            {"slot": 0, "token": "ddos_surge", "confidence": 0.12},
            {"slot": 0, "token": "clock_skew", "confidence": 0.52},
            {"slot": 0, "token": "cert_expired", "confidence": 0.48},
        ],
        "expected_root_cause": "cert_expired auth_503",
    },
    {
        "incident_id": "inc-queue-poison-pill",
        "n_hops": 3,
        "initial_budget": 5,
        "followup_budget": 20,
        "initial_observations": [
            {"slot": 0, "token": "retry_storm", "confidence": 0.55},
            {"slot": 0, "token": "bad_schema", "confidence": 0.45},
            {"slot": 1, "token": "queue_lag", "confidence": 0.92},
            {"slot": 1, "token": "broker_oom", "confidence": 0.57},
        ],
        "revisions": [
            {"slot": 0, "token": "retry_storm", "confidence": 0.56},
            {"slot": 2, "token": "oom_kill", "confidence": 0.52},
            {"slot": 2, "token": "deser_crash", "confidence": 0.48},
        ],
        "expected_root_cause": "bad_schema queue_lag deser_crash",
    },
    {
        "incident_id": "inc-replica-lag-failover",
        "n_hops": 3,
        "initial_budget": 6,
        "followup_budget": 18,
        "initial_observations": [
            {"slot": 0, "token": "read_timeout", "confidence": 0.54},
            {"slot": 0, "token": "write_timeout", "confidence": 0.46},
            {"slot": 1, "token": "wal_stall", "confidence": 0.60},
            {"slot": 1, "token": "disk_full", "confidence": 0.44},
            {"slot": 2, "token": "replica_lag", "confidence": 0.94},
        ],
        "revisions": [
            {"slot": 0, "token": "read_timeout", "confidence": 0.89},
            {"slot": 1, "token": "wal_stall", "confidence": 0.52},
            {"slot": 1, "token": "disk_full", "confidence": 0.48},
        ],
        "expected_root_cause": "read_timeout disk_full replica_lag",
    },
]


def get_default_incident_playbook() -> dict[str, float]:
    """Return a fresh isolated copy of the default incident root-cause playbook."""
    return deep_copy_data(_DEFAULT_INCIDENT_PLAYBOOK)


def get_default_incidents() -> list[dict[str, Any]]:
    """Return a fresh isolated copy of the default streaming incident timelines."""
    return deep_copy_data(_DEFAULT_INCIDENTS)


def generate_incident_workload(n_incidents: int = 5, *, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate a seeded streaming incident workload."""
    validate_int(n_incidents, "n_incidents", min_value=1, max_value=200)
    validate_int(seed, "seed")
    rng = random.Random(seed)
    templates = get_default_incidents()
    generated: list[dict[str, Any]] = []
    for idx in range(n_incidents):
        item = deep_copy_data(templates[idx % len(templates)])
        item["incident_id"] = f"{item['incident_id']}-{idx:03d}"
        for field in ("initial_observations", "revisions"):
            for obs in item[field]:
                delta = rng.uniform(-0.01, 0.01)
                obs["confidence"] = round(min(0.99, max(0.05, obs["confidence"] + delta)), 4)
        generated.append(item)
    return generated


def _make_playbook_context_specialist(playbook: dict[str, float]):
    table = dict(playbook)

    def playbook_context(board: Board, event: Hypothesis):
        level, span, signature = event.key
        if level == "phrase" and signature in table:
            posterior = noisy_or(event.confidence, table[signature])
            yield Action("playbook_context", ("reading", span, signature), posterior, 1.0, (event,))

    return playbook_context


def _validate_observation_list(
    raw_list: Any,
    name: str,
    n_hops: int,
    *,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    items = materialize_sequence(raw_list, name, allow_empty=allow_empty)
    cleaned: list[dict[str, Any]] = []
    for idx, obs in enumerate(items):
        if not isinstance(obs, Mapping):
            raise ValueError(f"{name}[{idx}] must be a mapping")
        for req_key in ("slot", "token", "confidence"):
            if req_key not in obs:
                raise ValueError(f"{name}[{idx}] missing required key {req_key!r}")
        slot = validate_int(obs["slot"], f"{name}[{idx}].slot", min_value=0, max_value=n_hops - 1)
        token = validate_single_token(obs["token"], f"{name}[{idx}].token")
        conf = validate_finite_float(
            obs["confidence"],
            f"{name}[{idx}].confidence",
            min_value=0.0,
            max_value=1.0,
        )
        cleaned.append({"slot": slot, "token": token, "confidence": conf})
    return cleaned


def _validate_incidents(incidents: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    raw_incidents = materialize_sequence(incidents, "incidents", allow_empty=False)
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, inc in enumerate(raw_incidents):
        if not isinstance(inc, Mapping):
            raise ValueError(f"incidents[{idx}] must be a mapping")
        for req_key in ("incident_id", "n_hops", "initial_observations", "revisions"):
            if req_key not in inc:
                raise ValueError(f"incidents[{idx}] missing required key {req_key!r}")
        incident_id = validate_identifier(inc["incident_id"], f"incidents[{idx}].incident_id")
        if incident_id in seen_ids:
            raise ValueError(f"duplicate incident_id {incident_id!r}")
        seen_ids.add(incident_id)
        n_hops = validate_int(inc["n_hops"], f"incidents[{idx}].n_hops", min_value=2, max_value=8)
        initial_budget = validate_int(
            inc.get("initial_budget", 6), f"incidents[{idx}].initial_budget", min_value=0
        )
        followup_budget = validate_int(
            inc.get("followup_budget", 18), f"incidents[{idx}].followup_budget", min_value=0
        )
        initial_obs = _validate_observation_list(
            inc["initial_observations"],
            f"incidents[{idx}].initial_observations",
            n_hops,
            allow_empty=False,
        )
        revisions = _validate_observation_list(
            inc["revisions"],
            f"incidents[{idx}].revisions",
            n_hops,
            allow_empty=True,
        )
        expected = inc.get("expected_root_cause")
        if expected is not None:
            expected = validate_phrase(expected, f"incidents[{idx}].expected_root_cause")
            if len(expected.split()) != n_hops:
                raise ValueError(
                    f"incidents[{idx}].expected_root_cause token count must match n_hops"
                )
        validated.append(
            {
                "incident_id": incident_id,
                "n_hops": n_hops,
                "initial_budget": initial_budget,
                "followup_budget": followup_budget,
                "initial_observations": initial_obs,
                "revisions": revisions,
                "expected_root_cause": expected,
            }
        )
    return validated


def _run_blackboard_incident(
    incident: dict[str, Any],
    playbook: dict[str, float],
    threshold: float,
) -> dict[str, Any]:
    n_hops = incident["n_hops"]
    goal = (0, n_hops)
    extend_chain = make_extend_phrase_specialist(max_span=n_hops, cost=2.0)
    context_playbook = _make_playbook_context_specialist(playbook)
    sources = (lexical, compose, extend_chain, context_playbook)

    controller = Controller(sources=sources)
    final_slots: list[dict[str, float]] = [{} for _ in range(n_hops)]

    for obs in incident["initial_observations"]:
        controller.observe(obs["slot"], obs["token"], obs["confidence"])
        final_slots[obs["slot"]][obs["token"]] = obs["confidence"]

    stage1_focus = uncertain_span(controller.board)
    stage1_stop, stage1_reading = controller.run(
        incident["initial_budget"], goal=goal, threshold=threshold
    )
    stage1_actions = len(controller.trace)

    stage1_current_hyps = [
        h for h in controller.board.entries.values() if controller.board.current(h)
    ]
    stage1_readings = list(controller.board.level("reading"))
    stage1_pending_actions = list(controller.pending.values())

    version_bumps = 0
    for rev in incident["revisions"]:
        posted = controller.observe(rev["slot"], rev["token"], rev["confidence"])
        final_slots[rev["slot"]][rev["token"]] = rev["confidence"]
        if posted.version > 1:
            version_bumps += 1

    invalidated_total = sum(
        1 for h in stage1_current_hyps if not controller.board.current(h)
    )
    invalidated_derived = sum(
        1
        for h in stage1_current_hyps
        if h.key[0] != "evidence" and not controller.board.current(h)
    )
    superseded_readings = sum(
        1 for h in stage1_readings if not controller.board.current(h)
    )
    pruned_stale_actions = sum(
        1 for act in stage1_pending_actions if not act.enabled(controller.board)
    )

    post_revision_focus = uncertain_span(controller.board)
    post_revision_ranked = controller.ranked()
    top_post_rev_score = (
        round(score(post_revision_ranked[0], post_revision_focus), 6)
        if post_revision_ranked
        else 0.0
    )

    final_stop, final_reading = controller.run(
        incident["followup_budget"], goal=goal, threshold=threshold
    )
    followup_actions = len(controller.trace) - stage1_actions

    active_readings = controller.board.level("reading")
    all_active_readings_current = all(
        controller.board.current(h) for h in active_readings
    )
    if isinstance(final_reading, Hypothesis):
        all_active_readings_current = (
            all_active_readings_current and controller.board.current(final_reading)
        )

    return {
        "controller": controller,
        "final_slots": final_slots,
        "stage1_focus": stage1_focus,
        "post_revision_focus": post_revision_focus,
        "top_post_rev_score": top_post_rev_score,
        "stage1_stop": stage1_stop,
        "stage1_reading": stage1_reading,
        "stage1_actions": stage1_actions,
        "followup_actions": followup_actions,
        "version_bumps": version_bumps,
        "invalidated_total": invalidated_total,
        "invalidated_derived": invalidated_derived,
        "superseded_readings": superseded_readings,
        "pruned_stale_actions": pruned_stale_actions,
        "final_stop": final_stop,
        "final_reading": final_reading,
        "all_active_readings_current": all_active_readings_current,
    }


def _run_blackboard_incident_lean(
    incident: dict[str, Any],
    playbook: dict[str, float],
    threshold: float,
) -> tuple[str, str | None, int]:
    n_hops = incident["n_hops"]
    goal = (0, n_hops)
    extend_chain = make_extend_phrase_specialist(max_span=n_hops, cost=2.0)
    context_playbook = _make_playbook_context_specialist(playbook)
    controller = Controller(sources=(lexical, compose, extend_chain, context_playbook))

    for obs in incident["initial_observations"]:
        controller.observe(obs["slot"], obs["token"], obs["confidence"])
    controller.run(incident["initial_budget"], goal=goal, threshold=threshold)

    for rev in incident["revisions"]:
        controller.observe(rev["slot"], rev["token"], rev["confidence"])
    final_stop, final_reading = controller.run(
        incident["followup_budget"], goal=goal, threshold=threshold
    )
    phrase = final_reading.key[2] if isinstance(final_reading, Hypothesis) else None
    return final_stop, phrase, len(controller.trace)


def _solve_blackboard_prevalidated(
    validated_incidents: list[dict[str, Any]],
    validated_playbook: dict[str, float],
    threshold: float,
) -> list[tuple[str, str, str | None, int]]:
    results: list[tuple[str, str, str | None, int]] = []
    for inc in validated_incidents:
        final_stop, phrase, actions = _run_blackboard_incident_lean(
            inc, validated_playbook, threshold
        )
        results.append((inc["incident_id"], final_stop, phrase, actions))
    return results


def _solve_greedy_prevalidated(
    validated_incidents: list[dict[str, Any]],
    validated_playbook: dict[str, float],
    threshold: float,
) -> list[tuple[str, bool, str | None]]:
    results: list[tuple[str, bool, str | None]] = []
    for inc in validated_incidents:
        slots: list[dict[str, float]] = [{} for _ in range(inc["n_hops"])]
        for obs in inc["initial_observations"]:
            slots[obs["slot"]][obs["token"]] = obs["confidence"]
        for rev in inc["revisions"]:
            slots[rev["slot"]][rev["token"]] = rev["confidence"]
        if all(bool(s) for s in slots):
            greedy = greedy_decode_slots(slots, validated_playbook, threshold)
            results.append((inc["incident_id"], greedy["recognized"], greedy["phrase"]))
        else:
            results.append((inc["incident_id"], False, None))
    return results


def solve_blackboard_batch(
    incidents: Iterable[Mapping[str, Any]],
    *,
    playbook: Mapping[str, float] | None = None,
    threshold: float = 0.90,
) -> list[tuple[str, str, str | None, int]]:
    """Run only the BB1 streaming revision triage across a batch (validates inputs once)."""
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_playbook = (
        get_default_incident_playbook()
        if playbook is None
        else validate_lexicon(playbook, "playbook")
    )
    validated_incidents = _validate_incidents(incidents)
    return _solve_blackboard_prevalidated(
        validated_incidents, validated_playbook, threshold_val
    )


def solve_greedy_batch(
    incidents: Iterable[Mapping[str, Any]],
    *,
    playbook: Mapping[str, float] | None = None,
    threshold: float = 0.90,
) -> list[tuple[str, bool, str | None]]:
    """Run only the final-telemetry greedy baseline across a batch (validates inputs once)."""
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validated_playbook = (
        get_default_incident_playbook()
        if playbook is None
        else validate_lexicon(playbook, "playbook")
    )
    validated_incidents = _validate_incidents(incidents)
    return _solve_greedy_prevalidated(validated_incidents, validated_playbook, threshold_val)


def _triage_single_incident(
    incident: dict[str, Any],
    playbook: dict[str, float],
    threshold: float,
) -> dict[str, Any]:
    n_hops = incident["n_hops"]
    outcome = _run_blackboard_incident(incident, playbook, threshold)
    controller = outcome["controller"]
    final_slots = outcome["final_slots"]
    stage1_focus = outcome["stage1_focus"]
    post_revision_focus = outcome["post_revision_focus"]
    top_post_rev_score = outcome["top_post_rev_score"]
    stage1_stop = outcome["stage1_stop"]
    stage1_reading = outcome["stage1_reading"]
    stage1_actions = outcome["stage1_actions"]
    followup_actions = outcome["followup_actions"]
    version_bumps = outcome["version_bumps"]
    invalidated_total = outcome["invalidated_total"]
    invalidated_derived = outcome["invalidated_derived"]
    superseded_readings = outcome["superseded_readings"]
    pruned_stale_actions = outcome["pruned_stale_actions"]
    final_stop = outcome["final_stop"]
    final_reading = outcome["final_reading"]
    all_active_readings_current = outcome["all_active_readings_current"]

    if all(bool(slot) for slot in final_slots):
        greedy = greedy_decode_slots(final_slots, playbook, threshold)
    else:
        greedy = {
            "phrase": None,
            "base_confidence": 0.0,
            "confidence": 0.0,
            "in_lexicon": False,
            "recognized": False,
        }

    expected = incident["expected_root_cause"]
    bb_phrase = final_reading.key[2] if isinstance(final_reading, Hypothesis) else None
    bb_conf = round(final_reading.confidence, 6) if isinstance(final_reading, Hypothesis) else 0.0
    bb_version = final_reading.version if isinstance(final_reading, Hypothesis) else 0
    stage1_phrase = stage1_reading.key[2] if isinstance(stage1_reading, Hypothesis) else None
    stage1_version = stage1_reading.version if isinstance(stage1_reading, Hypothesis) else 0

    greedy_correct = (
        (greedy["phrase"] == expected and greedy["recognized"]) if expected else None
    )
    bb_correct = (bb_phrase == expected and final_stop == "goal") if expected else None
    rescued = bool(expected and bb_correct and not greedy_correct)
    focus_shifted = stage1_focus != post_revision_focus

    return {
        "incident_id": incident["incident_id"],
        "n_hops": n_hops,
        "expected_root_cause": expected,
        "stage1_focus": list(stage1_focus) if stage1_focus is not None else None,
        "post_revision_focus": (
            list(post_revision_focus) if post_revision_focus is not None else None
        ),
        "focus_shifted": focus_shifted,
        "top_post_revision_priority": top_post_rev_score,
        "stage1_stop_reason": stage1_stop,
        "stage1_reading": stage1_phrase,
        "stage1_reading_version": stage1_version,
        "version_bumps": version_bumps,
        "invalidated_hypotheses": invalidated_total,
        "invalidated_derived_hypotheses": invalidated_derived,
        "superseded_readings": superseded_readings,
        "pruned_stale_actions": pruned_stale_actions,
        "final_stop_reason": final_stop,
        "final_reading": bb_phrase,
        "final_confidence": bb_conf,
        "final_reading_version": bb_version,
        "all_active_readings_current": all_active_readings_current,
        "greedy_diagnosis": greedy["phrase"],
        "greedy_confidence": greedy["confidence"],
        "greedy_recognized": greedy["recognized"],
        "greedy_correct": greedy_correct,
        "blackboard_correct": bb_correct,
        "rescued_from_greedy": rescued,
        "stage1_actions": stage1_actions,
        "followup_actions": followup_actions,
        "total_actions": len(controller.trace),
        "final_slot_evidence": deep_copy_data(final_slots),
    }


def run_use_case(
    incidents: Iterable[Mapping[str, Any]] | None = None,
    *,
    playbook: Mapping[str, float] | None = None,
    threshold: float = 0.90,
    seed: int = 42,
) -> dict[str, Any]:
    """Run streaming incident triage with live telemetry revision and transitive invalidation.

    When ``incidents`` is ``None``, ``seed == 42`` runs the canonical default timelines
    and any other integer ``seed`` generates deterministically perturbed timelines.
    """
    threshold_val = validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, strict_min=True
    )
    validate_int(seed, "seed")

    validated_playbook = (
        get_default_incident_playbook()
        if playbook is None
        else validate_lexicon(playbook, "playbook")
    )
    if incidents is None:
        raw_default = (
            get_default_incidents()
            if seed == 42
            else generate_incident_workload(len(_DEFAULT_INCIDENTS), seed=seed)
        )
        validated_incidents = _validate_incidents(raw_default)
    else:
        validated_incidents = _validate_incidents(incidents)

    records = [
        _triage_single_incident(inc, validated_playbook, threshold_val)
        for inc in validated_incidents
    ]

    total_incidents = len(records)
    evaluated = sum(1 for r in records if r["expected_root_cause"] is not None)
    resolved = sum(1 for r in records if r["final_stop_reason"] == "goal")
    greedy_exact = sum(1 for r in records if r["greedy_correct"] is True)
    bb_exact = sum(1 for r in records if r["blackboard_correct"] is True)
    rescued = sum(1 for r in records if r["rescued_from_greedy"])
    focus_shifts = sum(1 for r in records if r["focus_shifted"])
    total_invalidated = sum(r["invalidated_hypotheses"] for r in records)
    total_invalidated_derived = sum(r["invalidated_derived_hypotheses"] for r in records)
    total_superseded_readings = sum(r["superseded_readings"] for r in records)
    total_pruned_actions = sum(r["pruned_stale_actions"] for r in records)
    total_version_bumps = sum(r["version_bumps"] for r in records)
    total_actions = sum(r["total_actions"] for r in records)
    all_current = all(r["all_active_readings_current"] for r in records)

    greedy_acc = round(greedy_exact / evaluated, 4) if evaluated else 0.0
    bb_acc = round(bb_exact / evaluated, 4) if evaluated else 0.0

    metrics = {
        "total_incidents": total_incidents,
        "evaluated_incidents": evaluated,
        "resolved_incidents": resolved,
        "greedy_exact_matches": greedy_exact,
        "blackboard_exact_matches": bb_exact,
        "rescued_incidents": rescued,
        "greedy_accuracy": greedy_acc,
        "blackboard_accuracy": bb_acc,
        "accuracy_gain": round(bb_acc - greedy_acc, 4),
        "focus_shifts": focus_shifts,
        "total_version_bumps": total_version_bumps,
        "total_invalidated_hypotheses": total_invalidated,
        "total_invalidated_derived_hypotheses": total_invalidated_derived,
        "total_superseded_readings": total_superseded_readings,
        "total_pruned_stale_actions": total_pruned_actions,
        "all_active_readings_current": all_current,
        "total_actions_executed": total_actions,
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "threshold": threshold_val,
            "seed": seed,
            "incidents": records,
        },
    }
