"""Offline wall-clock, memory, baseline, and scaling benchmarks for practical use cases."""
from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from typing import Any, Callable, Sequence

from use_cases import (
    ocr_invoice_disambiguation,
    streaming_incident_triage,
    voice_command_routing,
)
from use_cases._common import validate_int, validate_lexicon


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolated percentile guaranteeing p95 >= p50 for any n >= 1."""
    if not sorted_values:
        raise ValueError("sorted_values must not be empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * weight


def _make_len_validator(expected_len: int, label: str) -> Callable[[Any], None]:
    def _validate(out: Any) -> None:
        if len(out) != expected_len:
            raise AssertionError(f"{label} length mismatch: {len(out)} != {expected_len}")
    return _validate


def _time_callable(
    fn: Callable[[], Any],
    runs: int,
    validator: Callable[[Any], None],
) -> dict[str, float]:
    """Measure pure solver wall-clock latency with perf_counter outside setup and validation."""
    warm_out = fn()
    validator(warm_out)

    outputs: list[Any] = []
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)
        outputs.append(out)

    for out in outputs:
        validator(out)

    ordered = sorted(samples_ms)
    mean_ms = sum(ordered) / len(ordered)
    p50_ms = _percentile(ordered, 50.0)
    p95_ms = _percentile(ordered, 95.0)
    if p95_ms < p50_ms:
        p95_ms = p50_ms
    ops_per_sec = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _measure_peak_memory_kb(fn: Callable[[], Any], validator: Callable[[Any], None]) -> float:
    """Measure peak Python heap allocation in an isolated tracemalloc pass, preserving caller state."""
    was_tracing = tracemalloc.is_tracing()
    prior_nframe = tracemalloc.get_traceback_limit() if was_tracing else 1
    if was_tracing:
        tracemalloc.stop()
    tracemalloc.start()
    try:
        out = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if was_tracing:
            tracemalloc.start(prior_nframe)
    validator(out)
    return round(peak_bytes / 1024.0, 3)


def _bench_ocr_invoice(runs: int, seed: int) -> dict[str, Any]:
    workload_size = 16
    budget = 12
    threshold = 0.90
    raw_lexicon = ocr_invoice_disambiguation.get_default_invoice_lexicon()
    raw_items = ocr_invoice_disambiguation.generate_invoice_workload(workload_size, seed=seed)

    # Pre-validate once outside timed loops so timings reflect pure solver work.
    lexicon = validate_lexicon(raw_lexicon, "lexicon")
    items = ocr_invoice_disambiguation._validate_invoice_items(raw_items)

    reference = ocr_invoice_disambiguation.run_use_case(
        raw_items, lexicon=raw_lexicon, budget=budget, threshold=threshold, seed=seed
    )
    ref_metrics = reference["metrics"]
    expected_resolved = ref_metrics["resolved_fields"]
    expected_greedy_rec = sum(1 for f in reference["result"]["fields"] if f["greedy_recognized"])

    def validate_bb(res: list[tuple[str, str, str | None, int]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} OCR results, got {len(res)}")
        resolved = sum(1 for _, stop, _, _ in res if stop == "goal")
        if resolved != expected_resolved:
            raise AssertionError(f"OCR resolved mismatch: {resolved} != {expected_resolved}")

    def validate_greedy(res: list[tuple[str, bool, str]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} greedy results, got {len(res)}")
        recognized = sum(1 for _, rec, _ in res if rec)
        if recognized != expected_greedy_rec:
            raise AssertionError(f"OCR greedy recognized mismatch: {recognized} != {expected_greedy_rec}")

    bb_fn = lambda: ocr_invoice_disambiguation._solve_blackboard_prevalidated(
        items, lexicon, budget, threshold
    )
    greedy_fn = lambda: ocr_invoice_disambiguation._solve_greedy_prevalidated(
        items, lexicon, threshold
    )

    timing = _time_callable(bb_fn, runs, validate_bb)
    baseline_timing = _time_callable(greedy_fn, runs, validate_greedy)
    peak_kb = _measure_peak_memory_kb(bb_fn, validate_bb)

    scale_runs = min(runs, 8)
    scaling: list[dict[str, Any]] = []
    for size in (8, 16, 32):
        s_items = ocr_invoice_disambiguation._validate_invoice_items(
            ocr_invoice_disambiguation.generate_invoice_workload(size, seed=seed)
        )
        s_fn = lambda batch=s_items: ocr_invoice_disambiguation._solve_blackboard_prevalidated(
            batch, lexicon, budget, threshold
        )
        s_timing = _time_callable(
            s_fn,
            scale_runs,
            _make_len_validator(size, "ocr_scaling"),
        )
        scaling.append(
            {
                "workload_size": size,
                "runs": scale_runs,
                "mean_ms": s_timing["mean_ms"],
                "p95_ms": s_timing["p95_ms"],
                "ops_per_sec": s_timing["ops_per_sec"],
            }
        )

    quality_metrics = {
        "workload_size": workload_size,
        "budget": budget,
        "greedy_accuracy": ref_metrics["greedy_accuracy"],
        "blackboard_accuracy": ref_metrics["blackboard_accuracy"],
        "accuracy_gain": ref_metrics["accuracy_gain"],
        "rescued_fields": ref_metrics["rescued_fields"],
        "total_actions_executed": ref_metrics["total_actions_executed"],
        "mean_actions_per_field": ref_metrics["mean_actions_per_field"],
    }

    return {
        "slug": ocr_invoice_disambiguation.SLUG,
        "runs": runs,
        **timing,
        "peak_memory_kb": peak_kb,
        "quality_metrics": quality_metrics,
        "baselines": {
            "greedy_top1": baseline_timing,
        },
        "scaling": scaling,
    }


def _bench_streaming_incident(runs: int, seed: int) -> dict[str, Any]:
    workload_size = 10
    threshold = 0.90
    raw_playbook = streaming_incident_triage.get_default_incident_playbook()
    raw_incidents = streaming_incident_triage.generate_incident_workload(workload_size, seed=seed)

    playbook = validate_lexicon(raw_playbook, "playbook")
    incidents = streaming_incident_triage._validate_incidents(raw_incidents)

    reference = streaming_incident_triage.run_use_case(
        raw_incidents, playbook=raw_playbook, threshold=threshold, seed=seed
    )
    ref_metrics = reference["metrics"]
    expected_resolved = ref_metrics["resolved_incidents"]
    expected_greedy_rec = sum(
        1 for inc in reference["result"]["incidents"] if inc["greedy_recognized"]
    )

    def validate_bb(res: list[tuple[str, str, str | None, int]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} incident results, got {len(res)}")
        resolved = sum(1 for _, stop, _, _ in res if stop == "goal")
        if resolved != expected_resolved:
            raise AssertionError(f"Incident resolved mismatch: {resolved} != {expected_resolved}")

    def validate_greedy(res: list[tuple[str, bool, str | None]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} greedy results, got {len(res)}")
        recognized = sum(1 for _, rec, _ in res if rec)
        if recognized != expected_greedy_rec:
            raise AssertionError(
                f"Incident greedy recognized mismatch: {recognized} != {expected_greedy_rec}"
            )

    bb_fn = lambda: streaming_incident_triage._solve_blackboard_prevalidated(
        incidents, playbook, threshold
    )
    greedy_fn = lambda: streaming_incident_triage._solve_greedy_prevalidated(
        incidents, playbook, threshold
    )

    timing = _time_callable(bb_fn, runs, validate_bb)
    baseline_timing = _time_callable(greedy_fn, runs, validate_greedy)
    peak_kb = _measure_peak_memory_kb(bb_fn, validate_bb)

    scale_runs = min(runs, 8)
    scaling: list[dict[str, Any]] = []
    for size in (5, 10, 20):
        s_inc = streaming_incident_triage._validate_incidents(
            streaming_incident_triage.generate_incident_workload(size, seed=seed)
        )
        s_fn = lambda batch=s_inc: streaming_incident_triage._solve_blackboard_prevalidated(
            batch, playbook, threshold
        )
        s_timing = _time_callable(
            s_fn,
            scale_runs,
            _make_len_validator(size, "incident_scaling"),
        )
        scaling.append(
            {
                "workload_size": size,
                "runs": scale_runs,
                "mean_ms": s_timing["mean_ms"],
                "p95_ms": s_timing["p95_ms"],
                "ops_per_sec": s_timing["ops_per_sec"],
            }
        )

    quality_metrics = {
        "workload_size": workload_size,
        "greedy_accuracy": ref_metrics["greedy_accuracy"],
        "blackboard_accuracy": ref_metrics["blackboard_accuracy"],
        "accuracy_gain": ref_metrics["accuracy_gain"],
        "rescued_incidents": ref_metrics["rescued_incidents"],
        "focus_shifts": ref_metrics["focus_shifts"],
        "total_invalidated_derived_hypotheses": ref_metrics["total_invalidated_derived_hypotheses"],
        "total_superseded_readings": ref_metrics["total_superseded_readings"],
        "total_pruned_stale_actions": ref_metrics["total_pruned_stale_actions"],
        "all_active_readings_current": ref_metrics["all_active_readings_current"],
    }

    return {
        "slug": streaming_incident_triage.SLUG,
        "runs": runs,
        **timing,
        "peak_memory_kb": peak_kb,
        "quality_metrics": quality_metrics,
        "baselines": {
            "greedy_final_snapshot": baseline_timing,
        },
        "scaling": scaling,
    }


def _bench_voice_routing(runs: int, seed: int) -> dict[str, Any]:
    workload_size = 16
    budget = 12
    threshold = 0.90
    raw_lexicon = voice_command_routing.get_default_intent_lexicon()
    raw_utterances = voice_command_routing.generate_voice_workload(workload_size, seed=seed)

    lexicon = validate_lexicon(raw_lexicon, "lexicon")
    utterances = voice_command_routing._validate_utterances(raw_utterances)

    reference = voice_command_routing.run_use_case(
        raw_utterances, lexicon=raw_lexicon, budget=budget, threshold=threshold, seed=seed
    )
    ref_metrics = reference["metrics"]
    expected_bb_resolved = ref_metrics["blackboard_resolved"]
    expected_unf_resolved = ref_metrics["unfocused_resolved"]
    expected_fifo_resolved = ref_metrics["fifo_resolved"]
    expected_greedy_rec = sum(
        1 for u in reference["result"]["utterances"] if u["greedy_recognized"]
    )

    def validate_bb(res: list[tuple[str, str, str | None, int]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} voice results, got {len(res)}")
        resolved = sum(1 for _, stop, _, _ in res if stop == "goal")
        if resolved != expected_bb_resolved:
            raise AssertionError(f"Voice BB resolved mismatch: {resolved} != {expected_bb_resolved}")

    def validate_unf(res: list[tuple[str, str, str | None, int]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} unfocused results, got {len(res)}")
        resolved = sum(1 for _, stop, _, _ in res if stop == "goal")
        if resolved != expected_unf_resolved:
            raise AssertionError(f"Unfocused resolved mismatch: {resolved} != {expected_unf_resolved}")

    def validate_fifo(res: list[tuple[str, str, str | None, int]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} FIFO results, got {len(res)}")
        resolved = sum(1 for _, stop, _, _ in res if stop == "goal")
        if resolved != expected_fifo_resolved:
            raise AssertionError(f"FIFO resolved mismatch: {resolved} != {expected_fifo_resolved}")

    def validate_greedy(res: list[tuple[str, bool, str]]) -> None:
        if len(res) != workload_size:
            raise AssertionError(f"Expected {workload_size} greedy results, got {len(res)}")
        recognized = sum(1 for _, rec, _ in res if rec)
        if recognized != expected_greedy_rec:
            raise AssertionError(f"Voice greedy recognized mismatch: {recognized} != {expected_greedy_rec}")

    bb_fn = lambda: voice_command_routing._solve_blackboard_prevalidated(
        utterances, lexicon, budget, threshold
    )
    unf_fn = lambda: voice_command_routing._solve_unfocused_prevalidated(
        utterances, lexicon, budget, threshold
    )
    fifo_fn = lambda: voice_command_routing._solve_fifo_prevalidated(
        utterances, lexicon, budget, threshold
    )
    greedy_fn = lambda: voice_command_routing._solve_greedy_prevalidated(
        utterances, lexicon, threshold
    )

    timing = _time_callable(bb_fn, runs, validate_bb)
    unf_timing = _time_callable(unf_fn, runs, validate_unf)
    fifo_timing = _time_callable(fifo_fn, runs, validate_fifo)
    greedy_timing = _time_callable(greedy_fn, runs, validate_greedy)
    peak_kb = _measure_peak_memory_kb(bb_fn, validate_bb)

    scale_runs = min(runs, 8)
    scaling: list[dict[str, Any]] = []
    for size in (8, 16, 32):
        s_utt = voice_command_routing._validate_utterances(
            voice_command_routing.generate_voice_workload(size, seed=seed)
        )
        s_fn = lambda batch=s_utt: voice_command_routing._solve_blackboard_prevalidated(
            batch, lexicon, budget, threshold
        )
        s_timing = _time_callable(
            s_fn,
            scale_runs,
            _make_len_validator(size, "voice_scaling"),
        )
        scaling.append(
            {
                "workload_size": size,
                "runs": scale_runs,
                "mean_ms": s_timing["mean_ms"],
                "p95_ms": s_timing["p95_ms"],
                "ops_per_sec": s_timing["ops_per_sec"],
            }
        )

    quality_metrics = {
        "workload_size": workload_size,
        "budget": budget,
        "greedy_accuracy": ref_metrics["greedy_accuracy"],
        "unfocused_accuracy": ref_metrics["unfocused_accuracy"],
        "fifo_accuracy": ref_metrics["fifo_accuracy"],
        "blackboard_accuracy": ref_metrics["blackboard_accuracy"],
        "rescued_over_greedy": ref_metrics["rescued_over_greedy"],
        "rescued_over_unfocused": ref_metrics["rescued_over_unfocused"],
        "rescued_over_fifo": ref_metrics["rescued_over_fifo"],
        "blackboard_total_actions": ref_metrics["blackboard_total_actions"],
        "unfocused_total_actions": ref_metrics["unfocused_total_actions"],
        "fifo_total_actions": ref_metrics["fifo_total_actions"],
        "action_savings_vs_unfocused_pct": ref_metrics["action_savings_vs_unfocused_pct"],
        "action_savings_vs_fifo_pct": ref_metrics["action_savings_vs_fifo_pct"],
    }

    return {
        "slug": voice_command_routing.SLUG,
        "runs": runs,
        **timing,
        "peak_memory_kb": peak_kb,
        "quality_metrics": quality_metrics,
        "baselines": {
            "unfocused_best_first": unf_timing,
            "unfocused_fifo": fifo_timing,
            "greedy_top1": greedy_timing,
        },
        "scaling": scaling,
    }


def run_benchmarks(*, runs: int = 25, seed: int = 42) -> dict[str, Any]:
    """Execute all offline use-case benchmarks and return structured measurements."""
    validate_int(runs, "runs", min_value=1, max_value=1000)
    validate_int(seed, "seed")
    entries = [
        _bench_ocr_invoice(runs, seed),
        _bench_streaming_incident(runs, seed),
        _bench_voice_routing(runs, seed),
    ]
    return {
        "seed": seed,
        "runs": runs,
        "benchmarks": entries,
    }


def _format_table(report: dict[str, Any]) -> str:
    header = (
        f"Blackboard Hypothesis Scheduler Benchmarks "
        f"(runs={report['runs']}, seed={report['seed']})"
    )
    cols = (
        f"{'Use Case':<28} {'Mean(ms)':>9} {'P50(ms)':>9} "
        f"{'P95(ms)':>9} {'Ops/s':>9} {'Peak(KB)':>9} {'BB Acc':>8}"
    )
    sep = "-" * len(cols)
    lines = [header, sep, cols, sep]
    for b in report["benchmarks"]:
        acc = b["quality_metrics"].get("blackboard_accuracy", 0.0)
        lines.append(
            f"{b['slug']:<28} {b['mean_ms']:>9.4f} {b['p50_ms']:>9.4f} "
            f"{b['p95_ms']:>9.4f} {b['ops_per_sec']:>9.2f} "
            f"{b['peak_memory_kb']:>9.3f} {acc:>8.4f}"
        )
    lines.append(sep)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline latency, memory, baseline, and scaling benchmarks."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON benchmark output.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=25,
        help="Number of timed iterations per benchmark (default: 25).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic workload seed (default: 42).",
    )
    args = parser.parse_args(argv)
    if args.runs < 1 or args.runs > 1000:
        parser.error("--runs must be between 1 and 1000")

    report = run_benchmarks(runs=args.runs, seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
