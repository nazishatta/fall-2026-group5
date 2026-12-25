"""The pass rule of the cross-fitted hotspot test (HOTSPOT_CROSS_FITTING_PROTOCOL.md, sections 4 and 5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def concentrated(result: Mapping[str, Any], alpha: float) -> bool | None:
    """Whether mistakes are concentrated on one map: beats chance, and the interval of the ratio is above 1.

    ``None`` when the validation split holds too few mistakes to test."""
    if not result["testable"]:
        return None
    return bool(result["p_value_vs_chance"] < alpha and result["interval"]["ratio"]["lower"] > 1.0)


def robustness_verdict(headline: bool | None, others: Sequence[bool | None]) -> str:
    """Whether the headline map's finding also holds on the robustness maps."""
    if headline is None or any(other is None for other in others):
        return "not testable (too few errors)"
    if not headline:
        return "does not hold on the headline map; nothing to check"
    if not others:
        return "holds on the headline map; no robustness map was given"
    held = sum(bool(other) for other in others)
    if held == len(others):
        return "holds"
    return f"holds in part ({held} of {len(others)} robustness maps)" if held else "does not hold"
