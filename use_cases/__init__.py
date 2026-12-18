"""Practical offline use cases exercising the blackboard hypothesis scheduler."""
from __future__ import annotations

from typing import Any

from . import (
    ocr_invoice_disambiguation,
    streaming_incident_triage,
    voice_command_routing,
)

USE_CASE_MODULES = (
    ocr_invoice_disambiguation,
    streaming_incident_triage,
    voice_command_routing,
)

USE_CASES_BY_SLUG = {mod.SLUG: mod for mod in USE_CASE_MODULES}


def run_all_use_cases(*, seed: int = 42) -> list[dict[str, Any]]:
    """Run all registered practical use cases deterministically."""
    return [mod.run_use_case(seed=seed) for mod in USE_CASE_MODULES]


__all__ = [
    "USE_CASE_MODULES",
    "USE_CASES_BY_SLUG",
    "ocr_invoice_disambiguation",
    "streaming_incident_triage",
    "voice_command_routing",
    "run_all_use_cases",
]
