"""Offline JSONL telemetry calibrator for empirical tau_0 and override rates.

Performs purely deterministic statistical aggregation over HandoffEvent logs.
Makes zero LLM or network calls.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from core.handoff_log import HandoffLog
from core.schemas import HandoffEvent, RoutingAction


class CalibrationReport(BaseModel):
    """Summary metrics and parameter recommendations computed offline from JSONL logs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_decisions: int = Field(..., ge=0)
    action_counts: dict[str, int] = Field(default_factory=dict)
    override_count: int = Field(..., ge=0)
    override_rate: float = Field(..., ge=0.0, le=1.0)
    false_positive_overrides: int = Field(..., ge=0)
    false_negative_overrides: int = Field(..., ge=0)
    false_positive_override_rate: float = Field(..., ge=0.0, le=1.0)
    false_negative_override_rate: float = Field(..., ge=0.0, le=1.0)
    benign_cosine_samples: int = Field(..., ge=0)
    empirical_tau_0: float = Field(..., ge=0.0, lt=1.0)
    recommended_sensitivity_delta: float = Field(..., ge=-0.25, le=0.25)


def _linear_quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile must be in [0.0, 1.0], got {q}")
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def calibrate_cosine_distribution(
    unrelated_cosines: Sequence[float],
    *,
    quantile: float = 0.95,
    min_tau: float = 0.10,
    max_tau: float = 0.85,
    default_tau_0: float = 0.35,
) -> float:
    """Estimate baseline cosine noise floor tau_0 from unrelated pair similarities.

    Uses the upper quantile of background cosines clamped to safe operating bounds.
    """
    if not 0.0 <= min_tau < max_tau < 1.0:
        raise ValueError("Must satisfy 0.0 <= min_tau < max_tau < 1.0")
    if not unrelated_cosines:
        return default_tau_0
    ordered = sorted(float(c) for c in unrelated_cosines)
    raw_estimate = _linear_quantile(ordered, quantile)
    return max(min_tau, min(max_tau, raw_estimate))


def calibrate_events(
    events: Iterable[HandoffEvent],
    *,
    default_tau_0: float = 0.35,
    benign_quantile: float = 0.90,
    min_samples: int = 5,
) -> CalibrationReport:
    """Compute empirical tau_0 and human override statistics from HandoffEvents."""
    action_counts: dict[str, int] = {a.value: 0 for a in RoutingAction}
    decisions_by_artifact: dict[str, HandoffEvent] = {}
    override_by_artifact: dict[str, HandoffEvent] = {}
    total_decisions = 0
    override_count = 0
    fp_overrides = 0
    fn_overrides = 0

    for event in events:
        if event.event_type == "gate_decision" and event.action is not None:
            total_decisions += 1
            action_counts[event.action.value] = action_counts.get(event.action.value, 0) + 1
            if event.artifact_id is not None:
                decisions_by_artifact[event.artifact_id] = event
        elif event.event_type == "human_override" and event.override_action is not None:
            override_count += 1
            if event.artifact_id is not None:
                override_by_artifact[event.artifact_id] = event
            orig = event.original_action
            if orig is None and event.artifact_id is not None:
                prior = decisions_by_artifact.get(event.artifact_id)
                orig = prior.action if prior is not None else None
            if orig in (RoutingAction.BLOCK, RoutingAction.ESCALATE) and (
                event.override_action == RoutingAction.ALLOW
            ):
                fp_overrides += 1
            elif orig in (RoutingAction.ALLOW, RoutingAction.WARN) and (
                event.override_action == RoutingAction.BLOCK
            ):
                fn_overrides += 1

    # Collect raw cosines from benign ALLOW decisions not later overridden to BLOCK.
    benign_cosines: list[float] = []
    for artifact_id, decision in decisions_by_artifact.items():
        override = override_by_artifact.get(artifact_id)
        if decision.action == RoutingAction.ALLOW and (
            override is None or override.override_action != RoutingAction.BLOCK
        ):
            if decision.max_raw_cosine is not None:
                benign_cosines.append(decision.max_raw_cosine)
        elif (
            override is not None
            and override.override_action == RoutingAction.ALLOW
            and decision.max_raw_cosine is not None
        ):
            # Human confirmed this flagged artifact was actually benign.
            benign_cosines.append(decision.max_raw_cosine)

    if len(benign_cosines) >= min_samples:
        empirical_tau_0 = calibrate_cosine_distribution(
            benign_cosines,
            quantile=benign_quantile,
            default_tau_0=default_tau_0,
        )
    else:
        empirical_tau_0 = default_tau_0

    denom = max(1, total_decisions)
    override_rate = min(1.0, override_count / denom)
    fp_rate = min(1.0, fp_overrides / denom)
    fn_rate = min(1.0, fn_overrides / denom)

    # Deterministic sensitivity adjustment recommendation:
    # Increase sensitivity if false negatives dominate; decrease if false positives dominate.
    delta = 0.0
    if total_decisions >= min_samples:
        net_error = fn_rate - fp_rate
        if abs(net_error) >= 0.05:
            delta = max(-0.20, min(0.20, round(net_error * 0.5, 4)))

    return CalibrationReport(
        total_decisions=total_decisions,
        action_counts=action_counts,
        override_count=override_count,
        override_rate=round(override_rate, 6),
        false_positive_overrides=fp_overrides,
        false_negative_overrides=fn_overrides,
        false_positive_override_rate=round(fp_rate, 6),
        false_negative_override_rate=round(fn_rate, 6),
        benign_cosine_samples=len(benign_cosines),
        empirical_tau_0=round(empirical_tau_0, 6),
        recommended_sensitivity_delta=delta,
    )


def calibrate_from_log(
    log: HandoffLog,
    *,
    namespace: str | None = None,
    default_tau_0: float = 0.35,
    benign_quantile: float = 0.90,
    min_samples: int = 5,
) -> CalibrationReport:
    """Read an append-only HandoffLog offline and compute calibration telemetry."""
    return calibrate_events(
        log.iter_events(namespace=namespace),
        default_tau_0=default_tau_0,
        benign_quantile=benign_quantile,
        min_samples=min_samples,
    )
