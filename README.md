# Blackboard hypothesis scheduler

A recognizer rates *pair* slightly above *pear*. A greedy decoder settles on *pair tree*. This Python simulation retains both words until a context rule can recognize *pear tree*. It starts with scored token alternatives and uses no audio files or trained models.

## Quickstart

Use Python 3.10 or newer from the repository root. All examples run offline using the standard library. No API keys are needed.

```sh
python -m blackboard
python -m blackboard --budget 3
python -m unittest discover -s tests -v
```

The default example reaches *pear tree* in six actions. A budget of three stops after composing the first candidate phrase, before contextual evidence can resolve the ambiguity. The trace distinguishes confidence in a hypothesis from the priority of the action that produced it.

## Control cycle

![Specialists propose blackboard actions until the goal, exhaustion or the budget ends the search.](docs/architecture.svg)

A span includes its start and excludes its end. Each label has its own version history through its supporting hypotheses. Revising a score invalidates work that depends on an older version, even through intervening phrases. Repeated triggers with identical supports produce a single action.

The controller focuses on the token span with the smallest gap between its two best readings. Each cycle re-rates eligible actions using predicted confidence times span length divided by cost, doubled for overlap with focus. Ties fall to a stable ordering of source, output and support identifiers.

Adjacent words produce a phrase with the product of their confidence scores. A small collocation table supplies context reliability $`r`$. Context combines it with phrase confidence $`p`$ as $`1 - (1-p)(1-r)`$. These scores and example rules are local heuristics. They illustrate how control affects interpretation without claiming calibrated probabilities.

## Practical Use Cases

Three offline operational workflows under `use_cases/` exercise `blackboard.control.Controller`, `blackboard.model.Board`/`Action`, and `blackboard.sources.lexical`/`compose` alongside domain-specific phrase-extension and context specialists:

1. **Noisy OCR Invoice Line-Item Disambiguation** (`use_cases/ocr_invoice_disambiguation.py`): Decodes multi-token financial and shipping phrases (2- and 3-token spans such as *net thirty*, *due on receipt*, and *gross dock weight*) from noisy OCR candidate lattices under a per-field action budget (`budget=12`). Competing runner-up tokens survive until domain phrase reliability resolves them, improving accuracy from `12.5%` (greedy top-1) to `100.0%` across the 8-field default batch (`7` rescued fields, `6.625` mean actions/field).
2. **Streaming Incident Triage with Transitive Hypothesis Revision** (`use_cases/streaming_incident_triage.py`): Runs multi-stage SRE outage triage across 2- and 3-hop service timelines where delayed telemetry arrives mid-flight and revises upstream symptom confidences. Demonstrates `Board` version increments (`10` bumps), transitive invalidation of stale derived chains (`22` derived hypotheses and `2` superseded readings across `5` incidents), pruning of `5` stale pending actions, and `2` cross-span focus shifts while improving accuracy from `20.0%` (final-snapshot greedy) to `100.0%`.
3. **Budget-Constrained Voice Command Intent Routing** (`use_cases/voice_command_routing.py`): Routes 3-slot ambiguous voice commands under a tight per-utterance compute budget (`budget=12`), comparing the focus-guided BB1 `Controller` against three fair baselines sharing identical lattices and domain rules: greedy top-1 ASR (`12.5%`), unfocused FIFO blackboard (`0.0%`, `96` actions), and unfocused best-first blackboard without `uncertain_span` focus (`12.5%`, `91` actions). Focus-guided scheduling resolves `100.0%` (`8/8`) in `77` total actions (`9.625` actions/utterance); at generous budgets (`budget=20` and `budget=80`), unfocused best-first and FIFO also converge to `100.0%`, confirming focus-guided control saves `31.86%` and `82.50%` actions respectively.

Run all practical use cases offline:

```sh
python -m use_cases
python -m use_cases --json
python -m use_cases --use-case voice_command_routing --json
```

## Benchmarks

Run the deterministic offline benchmark suite (standard library only, `time.perf_counter()` timing over pre-validated solver batches with fixture setup and schema validation excluded, plus isolated `tracemalloc` peak heap measurement):

```sh
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 25 --seed 42
```

Measured local results (Python 3.13, `runs=25`, `seed=42`, offline standard library):

| Use Case | Batch Size | Mean (ms) | P50 (ms) | P95 (ms) | Batches/s | Peak Heap (KB) | Accuracy (Greedy -> BB1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ocr_invoice_disambiguation` | 16 fields | 2.84 | 2.76 | 2.84 | 352.62 | 12.93 | `12.5% -> 100.0%` (14 rescued) |
| `streaming_incident_triage` | 10 incidents | 3.55 | 3.52 | 3.66 | 281.85 | 15.62 | `20.0% -> 100.0%` (8 rescued, 44 derived invalidated) |
| `voice_command_routing` | 16 utterances | 5.24 | 5.24 | 5.28 | 190.74 | 14.82 | `12.5% -> 100.0%` (vs `12.5%` unfocused, `0.0%` FIFO) |

Baseline timing and scaling notes: pure greedy top-1 decoding completes each pre-validated batch in `0.030-0.037 ms` but loses `80.0-87.5` percentage points of accuracy on ambiguous spans; on `voice_command_routing` (`budget=12`), focus-guided BB1 (`5.24 ms`, `154` actions) runs faster than both unfocused best-first (`5.64 ms`, `182` actions) and unfocused FIFO (`8.21 ms`, `192` actions) while raising within-budget accuracy to `100.0%`. Wall-clock latency scales linearly across batch sizes (`8 -> 16 -> 32` for OCR/voice and `5 -> 10 -> 20` for incident triage), and all `quality_metrics` are deterministic across `PYTHONHASHSEED` values.

## Code map

| File | Responsibility |
| --- | --- |
| `blackboard/__init__.py` | Declares the package. |
| `blackboard/model.py` | Holds hypotheses, span keys, versions and action preconditions. |
| `blackboard/sources.py` | Proposes lexical, phrase and contextual interpretations from board events. |
| `blackboard/control.py` | Deduplicates proposals, selects focus, scores work and checks stopping conditions. |
| `blackboard/__main__.py` | Runs the greedy comparison and prints a decision trace. |
| `use_cases/__init__.py` | Registers the practical use-case modules and batch runner. |
| `use_cases/__main__.py` | Runs practical use cases from the CLI in text or JSON mode. |
| `use_cases/_common.py` | Shared input validation, phrase-extension specialist, greedy decoder and FIFO/unfocused ablations. |
| `use_cases/ocr_invoice_disambiguation.py` | Disambiguates noisy multi-token OCR invoice phrases under action budgets. |
| `use_cases/streaming_incident_triage.py` | Performs multi-stage SRE outage triage with live evidence revision and transitive invalidation. |
| `use_cases/voice_command_routing.py` | Routes ambiguous voice commands under tight compute budgets against greedy, unfocused and FIFO baselines. |
| `benchmarks/__init__.py` | Declares the offline benchmark package. |
| `benchmarks/bench_use_cases.py` | Measures wall-clock latency percentiles, throughput, isolated peak memory, baselines and batch scaling. |
| `tests/__init__.py` | Identifies the test package. |
| `tests/test_control.py` | Tests disambiguation, evidence replacement, scheduling and deterministic bounds. |
| `tests/test_use_cases.py` | Tests use-case accuracy, invalidation invariants, copy isolation, input validation, determinism and benchmarks. |

## Sources

[The Hearsay-II Speech-Understanding System](https://mas.cs.umass.edu/Documents/Erman_Hearsay80.pdf) motivates competing hypotheses, specialist triggers and selective attention. [Integrating Diverse Reasoning Methods in the BB1 Blackboard Control Architecture](https://cdn.aaai.org/AAAI/1987/AAAI87-006.pdf) describes updating and re-rating candidate actions as control decisions change.
