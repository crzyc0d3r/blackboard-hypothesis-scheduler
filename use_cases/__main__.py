"""CLI entrypoint for running practical blackboard hypothesis scheduler use cases."""
from __future__ import annotations

import argparse
import json
from typing import Sequence

from . import USE_CASE_MODULES, USE_CASES_BY_SLUG


def _format_human_summary(outputs: list[dict]) -> str:
    lines: list[str] = []
    for entry in outputs:
        lines.append(f"[{entry['slug']}] {entry['title']}")
        lines.append(f"  {entry['summary']}")
        for key, value in entry["metrics"].items():
            lines.append(f"  - {key}: {value}")
        lines.append("")
    return "\n".join(lines).rstrip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run practical offline use cases for the blackboard hypothesis scheduler."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    parser.add_argument(
        "--use-case",
        choices=sorted(USE_CASES_BY_SLUG),
        default=None,
        help="Run a single use case by slug.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Deterministic integer seed; default 42 runs canonical fixtures, "
            "other integers generate seeded confidence perturbations."
        ),
    )
    args = parser.parse_args(argv)

    if args.use_case is not None:
        modules = (USE_CASES_BY_SLUG[args.use_case],)
    else:
        modules = USE_CASE_MODULES

    outputs = [mod.run_use_case(seed=args.seed) for mod in modules]
    if args.json:
        print(json.dumps({"use_cases": outputs}, indent=2))
    else:
        print(_format_human_summary(outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
