"""Comprehensive unit, invariant, isolation, validation, and benchmark tests."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tracemalloc
import unittest
from pathlib import Path

from benchmarks import bench_use_cases
from use_cases import (
    USE_CASES_BY_SLUG,
    ocr_invoice_disambiguation,
    run_all_use_cases,
    streaming_incident_triage,
    voice_command_routing,
)
from use_cases import _common as uc_common

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_env(hash_seed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return env


def _ref_noisy_or(phrase_conf: float, reliability: float) -> float:
    """Independent reference implementation of 1 - (1 - p)(1 - r) for test oracles."""
    return 1.0 - (1.0 - phrase_conf) * (1.0 - reliability)


class OcrInvoiceDisambiguationTests(unittest.TestCase):
    def test_default_exact_metrics_and_independent_oracle(self):
        self.assertAlmostEqual(uc_common.noisy_or(0.4, 0.9), 0.94, places=9)

        out = ocr_invoice_disambiguation.run_use_case()
        self.assertEqual(out["slug"], "ocr_invoice_disambiguation")
        m = out["metrics"]
        self.assertEqual(m["total_fields"], 8)
        self.assertEqual(m["evaluated_fields"], 8)
        self.assertEqual(m["resolved_fields"], 8)
        self.assertEqual(m["greedy_exact_matches"], 1)
        self.assertEqual(m["blackboard_exact_matches"], 8)
        self.assertEqual(m["rescued_fields"], 7)
        self.assertEqual(m["greedy_accuracy"], 0.125)
        self.assertEqual(m["blackboard_accuracy"], 1.0)
        self.assertEqual(m["accuracy_gain"], 0.875)
        self.assertEqual(m["total_actions_executed"], 53)
        self.assertEqual(m["mean_actions_per_field"], 6.625)
        self.assertEqual(m["budget_stops"], 0)
        self.assertEqual(m["budget_utilization"], 0.5521)

        lexicon = ocr_invoice_disambiguation.get_default_invoice_lexicon()
        fields_by_id = {f["field_id"]: f for f in out["result"]["fields"]}

        # Truly independent noisy-OR oracle check on every decoded field (does not call _common.noisy_or).
        for rec in fields_by_id.values():
            self.assertEqual(rec["blackboard_stop_reason"], "goal")
            self.assertEqual(rec["blackboard_phrase"], rec["expected_phrase"])
            tokens = rec["expected_phrase"].split()
            prod = math.prod(
                rec["slot_candidates"][i][tok] for i, tok in enumerate(tokens)
            )
            expected_posterior = round(_ref_noisy_or(prod, lexicon[rec["expected_phrase"]]), 6)
            self.assertAlmostEqual(rec["blackboard_confidence"], expected_posterior, places=6)

        # Verify focus-doubled priority on the tightest-margin blurry slot.
        pay = fields_by_id["inv-payment-term"]
        self.assertEqual(pay["initial_focus"], [0, 1])
        self.assertAlmostEqual(pay["top_initial_priority"], 0.54 * 2.0, places=6)
        self.assertEqual(pay["greedy_phrase"], "met thirty")
        self.assertFalse(pay["greedy_correct"])
        self.assertTrue(pay["rescued_from_greedy"])
        self.assertEqual(pay["actions_executed"], 6)
        self.assertAlmostEqual(pay["blackboard_confidence"], 0.97185, places=6)

        # Verify 3-token phrase rescues.
        due = fields_by_id["inv-due-terms"]
        self.assertEqual(due["greedy_phrase"], "clue on receipt")
        self.assertEqual(due["blackboard_phrase"], "due on receipt")
        self.assertEqual(due["actions_executed"], 10)
        dock = fields_by_id["inv-dock-weight"]
        self.assertEqual(dock["greedy_phrase"], "cross dock weight")
        self.assertEqual(dock["blackboard_phrase"], "gross dock weight")
        self.assertEqual(dock["actions_executed"], 9)

        # Verify control field where greedy already succeeds has zero regression and exact posterior.
        ctrl = fields_by_id["inv-po-control"]
        self.assertEqual(ctrl["greedy_phrase"], "purchase order")
        self.assertTrue(ctrl["greedy_correct"])
        self.assertTrue(ctrl["blackboard_correct"])
        self.assertFalse(ctrl["rescued_from_greedy"])
        self.assertEqual(ctrl["actions_executed"], 4)
        expected_ctrl_conf = round(_ref_noisy_or(0.89 * 0.95, lexicon["purchase order"]), 6)
        self.assertAlmostEqual(ctrl["greedy_confidence"], expected_ctrl_conf, places=6)
        self.assertAlmostEqual(ctrl["blackboard_confidence"], expected_ctrl_conf, places=6)

        # Batch helpers must match run_use_case exactly.
        items = ocr_invoice_disambiguation.get_default_invoice_items()
        bb_batch = ocr_invoice_disambiguation.solve_blackboard_batch(items)
        greedy_batch = ocr_invoice_disambiguation.solve_greedy_batch(items)
        self.assertEqual(
            [(r["field_id"], r["blackboard_stop_reason"], r["blackboard_phrase"], r["actions_executed"])
             for r in out["result"]["fields"]],
            bb_batch,
        )
        self.assertEqual(
            [(r["field_id"], r["greedy_recognized"], r["greedy_phrase"])
             for r in out["result"]["fields"]],
            greedy_batch,
        )

    def test_budget_boundaries_threshold_unlabeled_zero_confidence_and_four_slot(self):
        zero_budget = ocr_invoice_disambiguation.run_use_case(budget=0)
        self.assertEqual(zero_budget["metrics"]["resolved_fields"], 0)
        self.assertEqual(zero_budget["metrics"]["total_actions_executed"], 0)
        self.assertEqual(zero_budget["metrics"]["budget_stops"], 8)
        self.assertEqual(zero_budget["metrics"]["budget_utilization"], 0.0)

        tight = ocr_invoice_disambiguation.run_use_case(budget=5)
        self.assertEqual(tight["metrics"]["resolved_fields"], 1)
        self.assertEqual(tight["metrics"]["budget_stops"], 7)

        strict_thresh = ocr_invoice_disambiguation.run_use_case(threshold=0.995)
        self.assertEqual(strict_thresh["metrics"]["resolved_fields"], 0)

        # Unlabeled field and IN-LEXICON zero-confidence slot must match lexical > 0 semantics.
        custom = [
            {
                "field_id": "unlabeled-term",
                "token_slots": [{"met": 0.55, "net": 0.45}, {"thirty": 0.95}],
            },
            {
                "field_id": "dead-in-lexicon",
                "token_slots": [{"net": 0.0}, {"thirty": 0.95}],
                "expected_phrase": "net thirty",
            },
        ]
        res = ocr_invoice_disambiguation.run_use_case(custom)
        self.assertEqual(res["metrics"]["evaluated_fields"], 1)
        self.assertEqual(res["metrics"]["resolved_fields"], 1)
        self.assertEqual(res["result"]["fields"][0]["blackboard_phrase"], "net thirty")
        dead = res["result"]["fields"][1]
        self.assertEqual(dead["blackboard_stop_reason"], "exhausted")
        self.assertIsNone(dead["blackboard_phrase"])
        self.assertFalse(dead["greedy_recognized"])
        self.assertEqual(dead["greedy_confidence"], 0.0)
        self.assertFalse(dead["greedy_correct"])

        # 4-slot phrase exercises anchor_start=0 extension without non-zero-start span waste.
        four_slot = [
            {
                "field_id": "fob-4slot",
                "token_slots": [
                    {"tree": 0.53, "free": 0.47},
                    {"on": 0.93, "or": 0.55},
                    {"board": 0.94, "broad": 0.54},
                    {"origin": 0.95, "organ": 0.52},
                ],
                "expected_phrase": "free on board origin",
            }
        ]
        res4 = ocr_invoice_disambiguation.run_use_case(
            four_slot,
            lexicon={"free on board origin": 0.97},
            budget=30,
        )
        rec4 = res4["result"]["fields"][0]
        self.assertEqual(rec4["blackboard_stop_reason"], "goal")
        self.assertEqual(rec4["blackboard_phrase"], "free on board origin")
        self.assertFalse(
            any(
                step["source"] == "extend" and step["span"][0] != 0
                for step in rec4["trace"]
            )
        )

    def test_generator_input_seed_perturbation_and_tie_breaking(self):
        gen = (item for item in ocr_invoice_disambiguation.get_default_invoice_items())
        out_gen = ocr_invoice_disambiguation.run_use_case(gen)
        out_list = ocr_invoice_disambiguation.run_use_case()
        self.assertEqual(out_gen, out_list)

        # Non-default seed generates deterministic confidence perturbations while preserving accuracy.
        seeded_a = ocr_invoice_disambiguation.run_use_case(seed=99)
        seeded_b = ocr_invoice_disambiguation.run_use_case(seed=99)
        self.assertEqual(seeded_a, seeded_b)
        self.assertEqual(seeded_a["metrics"]["blackboard_accuracy"], 1.0)
        self.assertNotEqual(
            seeded_a["result"]["fields"][0]["blackboard_confidence"],
            out_list["result"]["fields"][0]["blackboard_confidence"],
        )

        tie_item = [
            {
                "field_id": "tie-case",
                "token_slots": [{"zeta": 0.5, "alpha": 0.5}, {"term": 0.9}],
                "expected_phrase": "alpha term",
            }
        ]
        res = ocr_invoice_disambiguation.run_use_case(
            tie_item, lexicon={"alpha term": 0.95, "zeta term": 0.95}
        )
        rec = res["result"]["fields"][0]
        self.assertEqual(rec["greedy_phrase"], "alpha term")
        self.assertEqual(rec["blackboard_phrase"], "alpha term")
        self.assertEqual(rec["trace"][0]["label"], "alpha")

    def test_deep_copy_isolation(self):
        baseline = ocr_invoice_disambiguation.run_use_case()

        def_items = ocr_invoice_disambiguation.get_default_invoice_items()
        def_items[0]["token_slots"][0]["net"] = 0.0
        def_items.clear()
        def_lex = ocr_invoice_disambiguation.get_default_invoice_lexicon()
        def_lex["net thirty"] = 0.0
        def_lex.clear()
        self.assertEqual(ocr_invoice_disambiguation.run_use_case(), baseline)

        first = ocr_invoice_disambiguation.run_use_case()
        first["result"]["fields"][0]["slot_candidates"][0]["net"] = 0.0
        first["result"]["fields"][0]["trace"].clear()
        first["metrics"]["blackboard_accuracy"] = 0.0
        self.assertEqual(ocr_invoice_disambiguation.run_use_case(), baseline)

        caller_items = ocr_invoice_disambiguation.get_default_invoice_items()
        snapshot = json.dumps(caller_items, sort_keys=True)
        out1 = ocr_invoice_disambiguation.run_use_case(caller_items)
        self.assertEqual(json.dumps(caller_items, sort_keys=True), snapshot)
        out1["result"]["fields"][0]["slot_candidates"][0]["met"] = 0.99
        self.assertEqual(json.dumps(caller_items, sort_keys=True), snapshot)
        self.assertEqual(ocr_invoice_disambiguation.run_use_case(caller_items), baseline)

    def test_single_violation_validation_errors(self):
        valid_item = {
            "field_id": "ok-1",
            "token_slots": [{"met": 0.55, "net": 0.45}, {"thirty": 0.95}],
            "expected_phrase": "net thirty",
        }
        with self.assertRaisesRegex(ValueError, "not bool"):
            ocr_invoice_disambiguation.run_use_case([valid_item], budget=True)
        with self.assertRaisesRegex(ValueError, "budget must be >= 0"):
            ocr_invoice_disambiguation.run_use_case([valid_item], budget=-1)
        with self.assertRaisesRegex(ValueError, "not bool"):
            ocr_invoice_disambiguation.run_use_case([valid_item], threshold=True)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            ocr_invoice_disambiguation.run_use_case([valid_item], threshold=float("nan"))
        with self.assertRaisesRegex(ValueError, "must be finite"):
            ocr_invoice_disambiguation.run_use_case([valid_item], threshold=float("inf"))
        with self.assertRaisesRegex(ValueError, "threshold must be > 0.0"):
            ocr_invoice_disambiguation.run_use_case([valid_item], threshold=0.0)
        with self.assertRaisesRegex(ValueError, "threshold must be <= 1.0"):
            ocr_invoice_disambiguation.run_use_case([valid_item], threshold=1.01)
        with self.assertRaisesRegex(ValueError, "not bool"):
            ocr_invoice_disambiguation.run_use_case([valid_item], seed=False)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            ocr_invoice_disambiguation.run_use_case([])
        with self.assertRaisesRegex(ValueError, "sequence or iterable"):
            ocr_invoice_disambiguation.run_use_case("not-a-list")
        with self.assertRaisesRegex(ValueError, "duplicate field_id"):
            ocr_invoice_disambiguation.run_use_case([valid_item, dict(valid_item)])
        with self.assertRaisesRegex(ValueError, "must not have leading or trailing whitespace"):
            ocr_invoice_disambiguation.run_use_case([{**valid_item, "field_id": " ok-1 "}])
        with self.assertRaisesRegex(ValueError, "must be a string"):
            ocr_invoice_disambiguation.run_use_case([{**valid_item, "field_id": ["unhashable"]}])
        with self.assertRaisesRegex(ValueError, "at least 2 slots"):
            ocr_invoice_disambiguation.run_use_case(
                [{"field_id": "short", "token_slots": [{"net": 0.9}]}]
            )
        with self.assertRaisesRegex(ValueError, "must not contain whitespace"):
            ocr_invoice_disambiguation.run_use_case(
                [{"field_id": "bad-tok", "token_slots": [{"net thirty": 0.9}, {"x": 0.9}]}]
            )
        with self.assertRaisesRegex(ValueError, "must be finite"):
            ocr_invoice_disambiguation.run_use_case(
                [{"field_id": "nan-conf", "token_slots": [{"net": float("nan")}, {"thirty": 0.9}]}]
            )
        with self.assertRaisesRegex(ValueError, "not bool"):
            ocr_invoice_disambiguation.run_use_case(
                [{"field_id": "bool-conf", "token_slots": [{"net": True}, {"thirty": 0.9}]}]
            )
        with self.assertRaisesRegex(ValueError, "must be a string"):
            ocr_invoice_disambiguation.run_use_case(
                [{"field_id": "bad-key", "token_slots": [{(1, 2): 0.5}, {"thirty": 0.9}]}]
            )
        with self.assertRaisesRegex(ValueError, "token count must match"):
            ocr_invoice_disambiguation.run_use_case(
                [{**valid_item, "expected_phrase": "net thirty days"}]
            )
        with self.assertRaisesRegex(ValueError, "lexicon must not be empty"):
            ocr_invoice_disambiguation.run_use_case([valid_item], lexicon={})
        with self.assertRaisesRegex(ValueError, "must use single spaces"):
            ocr_invoice_disambiguation.run_use_case([valid_item], lexicon={"net  thirty": 0.95})


class StreamingIncidentTriageTests(unittest.TestCase):
    def test_default_exact_invalidation_focus_shifts_and_independent_posteriors(self):
        out = streaming_incident_triage.run_use_case()
        self.assertEqual(out["slug"], "streaming_incident_triage")
        m = out["metrics"]
        self.assertEqual(m["total_incidents"], 5)
        self.assertEqual(m["evaluated_incidents"], 5)
        self.assertEqual(m["resolved_incidents"], 5)
        self.assertEqual(m["greedy_exact_matches"], 1)
        self.assertEqual(m["blackboard_exact_matches"], 5)
        self.assertEqual(m["rescued_incidents"], 4)
        self.assertEqual(m["greedy_accuracy"], 0.2)
        self.assertEqual(m["blackboard_accuracy"], 1.0)
        self.assertEqual(m["accuracy_gain"], 0.8)
        self.assertEqual(m["focus_shifts"], 2)
        self.assertEqual(m["total_version_bumps"], 10)
        self.assertEqual(m["total_invalidated_hypotheses"], 32)
        self.assertEqual(m["total_invalidated_derived_hypotheses"], 22)
        self.assertEqual(m["total_superseded_readings"], 2)
        self.assertEqual(m["total_pruned_stale_actions"], 5)
        self.assertTrue(m["all_active_readings_current"])
        self.assertEqual(m["total_actions_executed"], 66)

        playbook = streaming_incident_triage.get_default_incident_playbook()
        by_id = {r["incident_id"]: r for r in out["result"]["incidents"]}

        # Independent noisy-OR posterior verification across all 5 triaged incidents.
        for rec in by_id.values():
            tokens = rec["final_reading"].split()
            prod = math.prod(
                rec["final_slot_evidence"][i][tok] for i, tok in enumerate(tokens)
            )
            expected_post = round(_ref_noisy_or(prod, playbook[rec["final_reading"]]), 6)
            self.assertAlmostEqual(rec["final_confidence"], expected_post, places=6)

        # Confidence upgrade revision: v1 reading -> invalidated -> v2 reading.
        stampede = by_id["inc-cache-stampede"]
        self.assertEqual(stampede["stage1_reading"], "origin_504 cache_miss redis_evict")
        self.assertEqual(stampede["stage1_reading_version"], 1)
        self.assertEqual(stampede["superseded_readings"], 1)
        self.assertEqual(stampede["invalidated_derived_hypotheses"], 9)
        self.assertEqual(stampede["final_reading"], "origin_504 cache_miss redis_evict")
        self.assertEqual(stampede["final_reading_version"], 2)
        self.assertTrue(stampede["all_active_readings_current"])
        self.assertAlmostEqual(
            stampede["greedy_confidence"],
            round(_ref_noisy_or(0.88 * 0.84 * 0.93, playbook["origin_504 cache_miss redis_evict"]), 6),
            places=6,
        )

        # False-alarm falsification: v1 ddos_surge reading replaced by cert_expired.
        cert = by_id["inc-auth-cert-expiry"]
        self.assertEqual(cert["stage1_reading"], "ddos_surge auth_503")
        self.assertEqual(cert["superseded_readings"], 1)
        self.assertEqual(cert["pruned_stale_actions"], 1)
        self.assertEqual(cert["final_reading"], "cert_expired auth_503")
        self.assertEqual(cert["greedy_diagnosis"], "clock_skew auth_503")
        self.assertTrue(cert["rescued_from_greedy"])

        # Cross-span focus shifts after delayed telemetry arrives.
        poison = by_id["inc-queue-poison-pill"]
        self.assertEqual(poison["stage1_focus"], [0, 1])
        self.assertEqual(poison["post_revision_focus"], [2, 3])
        self.assertTrue(poison["focus_shifted"])

        replica = by_id["inc-replica-lag-failover"]
        self.assertEqual(replica["stage1_focus"], [0, 1])
        self.assertEqual(replica["post_revision_focus"], [1, 2])
        self.assertTrue(replica["focus_shifted"])
        self.assertEqual(replica["pruned_stale_actions"], 3)

        # Batch helpers match run_use_case.
        incidents = streaming_incident_triage.get_default_incidents()
        self.assertEqual(
            [(r["incident_id"], r["final_stop_reason"], r["final_reading"], r["total_actions"])
             for r in out["result"]["incidents"]],
            streaming_incident_triage.solve_blackboard_batch(incidents),
        )
        self.assertEqual(
            [(r["incident_id"], r["greedy_recognized"], r["greedy_diagnosis"])
             for r in out["result"]["incidents"]],
            streaming_incident_triage.solve_greedy_batch(incidents),
        )

    def test_transitive_three_hop_invalidation_zero_revision_and_empty_revisions(self):
        inc = {
            "incident_id": "inc-3hop-rev",
            "n_hops": 3,
            "initial_budget": 12,
            "followup_budget": 12,
            "initial_observations": [
                {"slot": 0, "token": "a", "confidence": 0.6},
                {"slot": 1, "token": "b", "confidence": 0.9},
                {"slot": 2, "token": "c", "confidence": 0.9},
            ],
            "revisions": [
                {"slot": 0, "token": "a", "confidence": 0.8},
            ],
            "expected_root_cause": "a b c",
        }
        out = streaming_incident_triage.run_use_case([inc], playbook={"a b c": 0.95})
        rec = out["result"]["incidents"][0]
        self.assertEqual(rec["stage1_reading"], "a b c")
        self.assertEqual(rec["stage1_reading_version"], 1)
        self.assertEqual(rec["superseded_readings"], 1)
        self.assertEqual(rec["invalidated_derived_hypotheses"], 4)
        self.assertEqual(rec["final_reading_version"], 2)
        self.assertAlmostEqual(
            rec["final_confidence"], round(_ref_noisy_or(0.8 * 0.9 * 0.9, 0.95), 6), places=6
        )
        self.assertTrue(rec["all_active_readings_current"])

        # Revising a symptom to 0.0 invalidates the reading and prevents greedy recognition too.
        zero_rev = {
            "incident_id": "inc-rev-zero",
            "n_hops": 2,
            "initial_budget": 10,
            "followup_budget": 10,
            "initial_observations": [
                {"slot": 0, "token": "cert_expired", "confidence": 0.8},
                {"slot": 1, "token": "auth_503", "confidence": 0.92},
            ],
            "revisions": [
                {"slot": 0, "token": "cert_expired", "confidence": 0.0},
            ],
            "expected_root_cause": "cert_expired auth_503",
        }
        z_out = streaming_incident_triage.run_use_case([zero_rev])
        z_rec = z_out["result"]["incidents"][0]
        self.assertEqual(z_rec["superseded_readings"], 1)
        self.assertEqual(z_rec["final_stop_reason"], "exhausted")
        self.assertIsNone(z_rec["final_reading"])
        self.assertFalse(z_rec["greedy_recognized"])
        self.assertEqual(z_rec["greedy_confidence"], 0.0)

        # Empty revisions list is allowed and leaves 0 invalidations.
        no_rev = {**inc, "incident_id": "inc-no-rev", "revisions": []}
        out_no_rev = streaming_incident_triage.run_use_case([no_rev], playbook={"a b c": 0.95})
        self.assertEqual(out_no_rev["metrics"]["total_version_bumps"], 0)
        self.assertEqual(out_no_rev["metrics"]["total_invalidated_hypotheses"], 0)
        self.assertEqual(out_no_rev["result"]["incidents"][0]["final_reading"], "a b c")

    def test_generator_input_seed_perturbation_and_deep_copy_isolation(self):
        baseline = streaming_incident_triage.run_use_case()
        gen = (inc for inc in streaming_incident_triage.get_default_incidents())
        self.assertEqual(streaming_incident_triage.run_use_case(gen), baseline)

        seeded = streaming_incident_triage.run_use_case(seed=99)
        self.assertEqual(seeded, streaming_incident_triage.run_use_case(seed=99))
        self.assertEqual(seeded["metrics"]["blackboard_accuracy"], 1.0)
        self.assertNotEqual(
            seeded["result"]["incidents"][0]["final_confidence"],
            baseline["result"]["incidents"][0]["final_confidence"],
        )

        defs = streaming_incident_triage.get_default_incidents()
        defs[0]["initial_observations"][0]["confidence"] = 0.0
        defs[0]["revisions"].clear()
        pb = streaming_incident_triage.get_default_incident_playbook()
        pb.clear()
        self.assertEqual(streaming_incident_triage.run_use_case(), baseline)

        first = streaming_incident_triage.run_use_case()
        first["result"]["incidents"][0]["final_slot_evidence"][0]["dns_spike"] = 0.0
        self.assertEqual(streaming_incident_triage.run_use_case(), baseline)

    def test_single_violation_validation_errors(self):
        valid_inc = streaming_incident_triage.get_default_incidents()[0]
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            streaming_incident_triage.run_use_case([])
        with self.assertRaisesRegex(ValueError, "duplicate incident_id"):
            streaming_incident_triage.run_use_case([valid_inc, dict(valid_inc)])
        with self.assertRaisesRegex(ValueError, "not bool"):
            streaming_incident_triage.run_use_case([{**valid_inc, "n_hops": True}])
        with self.assertRaisesRegex(ValueError, "n_hops must be >= 2"):
            streaming_incident_triage.run_use_case([{**valid_inc, "n_hops": 1}])
        with self.assertRaisesRegex(ValueError, "slot must be <= 2"):
            bad_obs = list(valid_inc["initial_observations"]) + [
                {"slot": 3, "token": "extra", "confidence": 0.5}
            ]
            streaming_incident_triage.run_use_case([{**valid_inc, "initial_observations": bad_obs}])
        with self.assertRaisesRegex(ValueError, "not bool"):
            bad_obs = [{"slot": True, "token": "x", "confidence": 0.5}]
            streaming_incident_triage.run_use_case([{**valid_inc, "initial_observations": bad_obs}])
        with self.assertRaisesRegex(ValueError, "must be finite"):
            bad_obs = [{"slot": 0, "token": "x", "confidence": float("-inf")}]
            streaming_incident_triage.run_use_case([{**valid_inc, "initial_observations": bad_obs}])
        with self.assertRaisesRegex(ValueError, "initial_budget must be >= 0"):
            streaming_incident_triage.run_use_case([{**valid_inc, "initial_budget": -1}])
        with self.assertRaisesRegex(ValueError, "followup_budget must be an integer, not bool"):
            streaming_incident_triage.run_use_case([{**valid_inc, "followup_budget": False}])


class VoiceCommandRoutingTests(unittest.TestCase):
    def test_default_four_way_comparison_focus_advantage_and_independent_posteriors(self):
        out = voice_command_routing.run_use_case()
        self.assertEqual(out["slug"], "voice_command_routing")
        m = out["metrics"]
        self.assertEqual(m["total_utterances"], 8)
        self.assertEqual(m["evaluated_utterances"], 8)
        self.assertEqual(m["greedy_exact_matches"], 1)
        self.assertEqual(m["greedy_accuracy"], 0.125)
        self.assertEqual(m["unfocused_resolved"], 1)
        self.assertEqual(m["unfocused_exact_matches"], 1)
        self.assertEqual(m["unfocused_accuracy"], 0.125)
        self.assertEqual(m["unfocused_total_actions"], 91)
        self.assertEqual(m["unfocused_budget_stops"], 7)
        self.assertEqual(m["fifo_resolved"], 0)
        self.assertEqual(m["fifo_exact_matches"], 0)
        self.assertEqual(m["fifo_accuracy"], 0.0)
        self.assertEqual(m["fifo_total_actions"], 96)
        self.assertEqual(m["fifo_budget_stops"], 8)
        self.assertEqual(m["blackboard_resolved"], 8)
        self.assertEqual(m["blackboard_exact_matches"], 8)
        self.assertEqual(m["blackboard_accuracy"], 1.0)
        self.assertEqual(m["blackboard_total_actions"], 77)
        self.assertEqual(m["blackboard_budget_stops"], 0)
        self.assertEqual(m["rescued_over_greedy"], 7)
        self.assertEqual(m["rescued_over_unfocused"], 7)
        self.assertEqual(m["rescued_over_fifo"], 8)
        self.assertEqual(m["action_savings_vs_unfocused_pct"], 15.38)
        self.assertEqual(m["action_savings_vs_fifo_pct"], 19.79)

        lexicon = voice_command_routing.get_default_intent_lexicon()
        by_id = {u["utterance_id"]: u for u in out["result"]["utterances"]}

        # Independent noisy-OR posterior verification across all 8 routed voice commands.
        for rec in by_id.values():
            tokens = rec["blackboard_command"].split()
            prod = math.prod(
                rec["slot_candidates"][i][tok] for i, tok in enumerate(tokens)
            )
            expected_post = round(_ref_noisy_or(prod, lexicon[rec["blackboard_command"]]), 6)
            self.assertAlmostEqual(rec["blackboard_confidence"], expected_post, places=6)

        lock = by_id["cmd-lock-door"]
        self.assertEqual(lock["initial_focus"], [0, 1])
        self.assertAlmostEqual(lock["top_initial_priority"], 0.53 * 2.0, places=6)
        self.assertEqual(lock["routed_intent"], "BODY_LOCK_REAR")
        self.assertEqual(lock["blackboard_actions"], 9)
        self.assertEqual(lock["unfocused_stop_reason"], "budget")
        self.assertEqual(lock["fifo_stop_reason"], "budget")

        brake = by_id["cmd-brake-check"]
        self.assertEqual(brake["initial_focus"], [1, 2])
        self.assertEqual(brake["routed_intent"], "DIAG_BRAKE_PRESSURE")

        dim = by_id["cmd-dim-lights"]
        self.assertAlmostEqual(
            dim["greedy_confidence"],
            round(_ref_noisy_or(0.89 * 0.91 * 0.94, lexicon["dim cabin lights"]), 6),
            places=6,
        )

        # Isolated batch solvers must agree with run_use_case exactly.
        utts = voice_command_routing.get_default_utterances()
        self.assertEqual(
            [(u["utterance_id"], u["blackboard_stop_reason"], u["blackboard_command"], u["blackboard_actions"])
             for u in out["result"]["utterances"]],
            voice_command_routing.solve_blackboard_batch(utts),
        )
        self.assertEqual(
            [(u["utterance_id"], u["unfocused_stop_reason"], u["unfocused_command"], u["unfocused_actions"])
             for u in out["result"]["utterances"]],
            voice_command_routing.solve_unfocused_batch(utts),
        )
        self.assertEqual(
            [(u["utterance_id"], u["fifo_stop_reason"], u["fifo_command"], u["fifo_actions"])
             for u in out["result"]["utterances"]],
            voice_command_routing.solve_fifo_batch(utts),
        )
        self.assertEqual(
            [(u["utterance_id"], u["greedy_recognized"], u["greedy_command"])
             for u in out["result"]["utterances"]],
            voice_command_routing.solve_greedy_batch(utts),
        )

    def test_ablation_fairness_zero_budget_and_zero_confidence_parity(self):
        # At budget=20, unfocused best-first also resolves 8/8 but needs 113 vs 77 actions.
        m20 = voice_command_routing.run_use_case(budget=20)["metrics"]
        self.assertEqual(m20["unfocused_exact_matches"], 8)
        self.assertEqual(m20["unfocused_total_actions"], 113)
        self.assertEqual(m20["blackboard_total_actions"], 77)
        self.assertEqual(m20["action_savings_vs_unfocused_pct"], 31.86)

        # At budget=80, FIFO also resolves 8/8 (proving FIFO is uncrippled) in 440 vs 77 actions.
        m80 = voice_command_routing.run_use_case(budget=80)["metrics"]
        self.assertEqual(m80["fifo_exact_matches"], 8)
        self.assertEqual(m80["fifo_total_actions"], 440)
        self.assertEqual(m80["blackboard_total_actions"], 77)
        self.assertEqual(m80["action_savings_vs_fifo_pct"], 82.5)

        # Zero budget cleanly executes 0 actions without division errors.
        m0 = voice_command_routing.run_use_case(budget=0)["metrics"]
        self.assertEqual(m0["blackboard_total_actions"], 0)
        self.assertEqual(m0["fifo_total_actions"], 0)
        self.assertEqual(m0["unfocused_total_actions"], 0)
        self.assertEqual(m0["action_savings_vs_fifo_pct"], 0.0)
        self.assertEqual(m0["action_savings_vs_unfocused_pct"], 0.0)

        # In-lexicon zero-confidence slot must not be recognized by greedy or any blackboard runner.
        zero_utt = [
            {
                "utterance_id": "dead-voice",
                "token_slots": [{"lock": 0.0}, {"rear": 0.95}, {"door": 0.95}],
                "expected_command": "lock rear door",
            }
        ]
        z_res = voice_command_routing.run_use_case(zero_utt)["result"]["utterances"][0]
        self.assertEqual(z_res["blackboard_stop_reason"], "exhausted")
        self.assertIsNone(z_res["blackboard_command"])
        self.assertFalse(z_res["greedy_recognized"])
        self.assertEqual(z_res["greedy_confidence"], 0.0)

        # Custom lexicon command produces fallback CUSTOM:: intent route.
        custom = [
            {
                "utterance_id": "custom-1",
                "token_slots": [{"stop": 0.55, "drop": 0.45}, {"valve": 0.95}],
                "expected_command": "drop valve",
            }
        ]
        res = voice_command_routing.run_use_case(custom, lexicon={"drop valve": 0.96})
        self.assertEqual(res["result"]["utterances"][0]["routed_intent"], "CUSTOM::DROP_VALVE")

    def test_generator_input_seed_perturbation_and_deep_copy_isolation(self):
        baseline = voice_command_routing.run_use_case()
        gen = (u for u in voice_command_routing.get_default_utterances())
        self.assertEqual(voice_command_routing.run_use_case(gen), baseline)

        seeded = voice_command_routing.run_use_case(seed=99)
        self.assertEqual(seeded, voice_command_routing.run_use_case(seed=99))
        self.assertEqual(seeded["metrics"]["blackboard_accuracy"], 1.0)
        self.assertNotEqual(
            seeded["result"]["utterances"][0]["blackboard_confidence"],
            baseline["result"]["utterances"][0]["blackboard_confidence"],
        )

        defs = voice_command_routing.get_default_utterances()
        defs[0]["token_slots"][0]["lock"] = 0.0
        lex = voice_command_routing.get_default_intent_lexicon()
        lex["lock rear door"] = 0.0
        self.assertEqual(voice_command_routing.run_use_case(), baseline)

        first = voice_command_routing.run_use_case()
        first["result"]["utterances"][0]["slot_candidates"][0]["lock"] = 0.0
        self.assertEqual(voice_command_routing.run_use_case(), baseline)

    def test_single_violation_validation_errors(self):
        valid_u = voice_command_routing.get_default_utterances()[0]
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            voice_command_routing.run_use_case([])
        with self.assertRaisesRegex(ValueError, "duplicate utterance_id"):
            voice_command_routing.run_use_case([valid_u, dict(valid_u)])
        with self.assertRaisesRegex(ValueError, "missing required key 'utterance_id'"):
            voice_command_routing.run_use_case([{"token_slots": valid_u["token_slots"]}])
        with self.assertRaisesRegex(ValueError, "missing required key 'token_slots'"):
            voice_command_routing.run_use_case([{"utterance_id": "u1"}])
        with self.assertRaisesRegex(ValueError, "not bool"):
            voice_command_routing.run_use_case([valid_u], budget=False)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            voice_command_routing.run_use_case([valid_u], threshold=float("nan"))


class CliDeterminismAndBenchmarkTests(unittest.TestCase):
    def test_use_cases_registry_and_repeatability(self):
        self.assertEqual(
            sorted(USE_CASES_BY_SLUG),
            [
                "ocr_invoice_disambiguation",
                "streaming_incident_triage",
                "voice_command_routing",
            ],
        )
        run1 = run_all_use_cases(seed=42)
        run2 = run_all_use_cases(seed=42)
        self.assertEqual(run1, run2)

    def test_use_cases_cli_json_seed_and_hashseed_determinism(self):
        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(p1.stdout, p2.stdout)
        payload = json.loads(p1.stdout)
        self.assertEqual(len(payload["use_cases"]), 3)
        for entry in payload["use_cases"]:
            self.assertIn("slug", entry)
            self.assertIn("title", entry)
            self.assertIn("summary", entry)
            self.assertIsInstance(entry["metrics"], dict)
            self.assertIsInstance(entry["result"], dict)

        # Distinct CLI --seed produces distinct perturbed confidences deterministically.
        p_seed99 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "99"],
            cwd=str(REPO_ROOT),
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertNotEqual(p1.stdout, p_seed99.stdout)
        seed99_data = json.loads(p_seed99.stdout)
        self.assertEqual(
            [u["metrics"]["blackboard_accuracy"] for u in seed99_data["use_cases"]],
            [1.0, 1.0, 1.0],
        )

        # Single use-case filter and ASCII human-readable output.
        p_single = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--use-case", "voice_command_routing", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        single_data = json.loads(p_single.stdout)
        self.assertEqual(len(single_data["use_cases"]), 1)
        self.assertEqual(single_data["use_cases"][0]["slug"], "voice_command_routing")

        p_human = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases"],
            cwd=str(REPO_ROOT),
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        p_human.stdout.encode("ascii")
        self.assertIn("ocr_invoice_disambiguation", p_human.stdout)
        self.assertIn("streaming_incident_triage", p_human.stdout)
        self.assertIn("voice_command_routing", p_human.stdout)

    def test_benchmarks_cli_schema_hashseed_tracemalloc_and_validation(self):
        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "4", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_clean_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "4", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        d1 = json.loads(p1.stdout)
        d2 = json.loads(p2.stdout)
        self.assertEqual(len(d1["benchmarks"]), 3)
        self.assertEqual(len(d2["benchmarks"]), 3)

        for b1, b2 in zip(d1["benchmarks"], d2["benchmarks"]):
            self.assertEqual(b1["slug"], b2["slug"])
            self.assertEqual(b1["runs"], 4)
            self.assertEqual(b1["quality_metrics"], b2["quality_metrics"])
            for metric_name in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = b1[metric_name]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0.0)
            self.assertGreaterEqual(b1["p95_ms"], b1["p50_ms"])
            self.assertEqual(len(b1["scaling"]), 3)
            self.assertTrue(all(entry["runs"] == 4 for entry in b1["scaling"]))
            self.assertTrue(b1["baselines"])

        # Single-run and non-default seed support (including scaling runs == 1).
        p_one = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "1", "--seed", "7"],
            cwd=str(REPO_ROOT),
            env=_clean_env("7"),
            capture_output=True,
            text=True,
            check=True,
        )
        d_one = json.loads(p_one.stdout)
        for b in d_one["benchmarks"]:
            self.assertEqual(b["runs"], 1)
            self.assertTrue(all(entry["runs"] == 1 for entry in b["scaling"]))
            self.assertGreaterEqual(b["p95_ms"], b["p50_ms"])
            self.assertEqual(b["quality_metrics"]["blackboard_accuracy"], 1.0)

        # Caller-owned tracemalloc state must be preserved across run_benchmarks.
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start(2)
        try:
            bench_use_cases.run_benchmarks(runs=1, seed=42)
            self.assertTrue(tracemalloc.is_tracing())
            if not was_tracing:
                self.assertEqual(tracemalloc.get_traceback_limit(), 2)
        finally:
            if not was_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()

        # Human table output is pure ASCII.
        p_table = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "2"],
            cwd=str(REPO_ROOT),
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        p_table.stdout.encode("ascii")
        self.assertIn("voice_command_routing", p_table.stdout)

        # Invalid CLI and programmatic benchmark arguments fail cleanly.
        p_bad = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_bad.returncode, 2)

        with self.assertRaisesRegex(ValueError, "not bool"):
            bench_use_cases.run_benchmarks(runs=True)
        with self.assertRaisesRegex(ValueError, "runs must be >= 1"):
            bench_use_cases.run_benchmarks(runs=0)


if __name__ == "__main__":
    unittest.main()
