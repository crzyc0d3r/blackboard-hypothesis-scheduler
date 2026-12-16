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

```mermaid
flowchart TD
    A[Scored tokens] --> B[Versioned blackboard]
    B --> C[Lexical, composition and context specialists]
    C --> D[Bind supports and predict outputs]
    D --> E[Drop stale actions and choose focus]
    E --> F{Goal, exhaustion or budget?}
    F -->|Yes| G[Return status and trace]
    F -->|No| H[Execute highest rated action]
    H --> B
```

A span includes its start and excludes its end. Each label has its own version history through its supporting hypotheses. Revising a score invalidates work that depends on an older version, even through intervening phrases. Repeated triggers with identical supports produce a single action.

The controller focuses on the token span with the smallest gap between its two best readings. Each cycle re-rates eligible actions using predicted confidence times span length divided by cost, doubled for overlap with focus. Ties fall to a stable ordering of source, output and support identifiers.

Adjacent words produce a phrase with the product of their confidence scores. A small collocation table supplies context reliability *r*. Context combines it with phrase confidence *p* as `1 - (1 - p) * (1 - r)`. These scores and example rules are local heuristics. They illustrate how control affects interpretation without claiming calibrated probabilities.

## Code map

| File | Responsibility |
| --- | --- |
| `blackboard/__init__.py` | Declares the package. |
| `blackboard/model.py` | Holds hypotheses, span keys, versions and action preconditions. |
| `blackboard/sources.py` | Proposes lexical, phrase and contextual interpretations from board events. |
| `blackboard/control.py` | Deduplicates proposals, selects focus, scores work and checks stopping conditions. |
| `blackboard/__main__.py` | Runs the greedy comparison and prints a decision trace. |
| `tests/__init__.py` | Identifies the test package. |
| `tests/test_control.py` | Tests disambiguation, evidence replacement, scheduling and deterministic bounds. |

## Sources

[The Hearsay-II Speech-Understanding System](https://mas.cs.umass.edu/Documents/Erman_Hearsay80.pdf) motivates competing hypotheses, specialist triggers and selective attention. [Integrating Diverse Reasoning Methods in the BB1 Blackboard Control Architecture](https://cdn.aaai.org/AAAI/1987/AAAI87-006.pdf) describes updating and re-rating candidate actions as control decisions change.
