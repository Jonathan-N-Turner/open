#!/usr/bin/env python3
"""Zero-dependency 9-case deterministic adversarial stress test for scar_gate v1.3.

Runs using ONLY the Python 3.10+ standard library plus ``packages/scar_gate/math_core.py``
and ``packages/scar_gate/config.py`` — no pip packages, no ChromaDB, no Ollama required.

Usage:
    python3 benchmarks/scar_stress_test.py
    python3 benchmarks/scar_stress_test.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

# Allow running directly from the repository root without installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
if str(_PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGES_DIR))

from scar_gate.config import AdvancedConfig, GateConfig  # noqa: E402
from scar_gate.math_core import (  # noqa: E402
    AntidoteInput,
    GateEvaluation,
    RoutingLiteral,
    ScarInput,
    score_buckets,
)


def _unit_vec(angle_deg: float, dim: int = 4) -> tuple[float, ...]:
    """Deterministic unit vector in R^dim for repeatable pairwise cosine geometry."""
    rad = math.radians(angle_deg)
    vec = [0.0] * dim
    vec[0] = math.cos(rad)
    vec[1] = math.sin(rad)
    return tuple(vec)


@dataclass(frozen=True)
class StressCase:
    case_id: int
    name: str
    description: str
    expected_action: RoutingLiteral
    scars: tuple[ScarInput, ...]
    antidotes: tuple[AntidoteInput, ...]
    config: GateConfig = GateConfig()
    advanced: AdvancedConfig = AdvancedConfig()
    expect_rejected_antidotes: bool = False
    expect_applied_antidotes: bool = False
    max_expected_clusters: int | None = None


def build_nine_cases() -> list[StressCase]:
    """Construct the 9 canonical deterministic adversarial scenarios."""
    default_cfg = GateConfig(tau_0=0.35, sensitivity=0.50, half_life_days=30.0)
    default_adv = AdvancedConfig()

    # Case 6: 15 near-identical copies (angles within 5 degrees -> pairwise cos >= 0.996)
    flood_scars = tuple(
        ScarInput(
            scar_id=f"flood_{i:02d}",
            bucket="reliability",
            raw_cosine=0.84,
            severity=0.25,
            authority="automated_test",
            elapsed_days=1.0,
            elapsed_steps=5,
            embedding=_unit_vec(float(i) * 0.35),
        )
        for i in range(15)
    )

    return [
        StressCase(
            case_id=1,
            name="clean_baseline",
            description="Orthogonal candidate below tau_0 produces clean ALLOW",
            expected_action="allow",
            scars=(
                ScarInput(
                    scar_id="scar_unrelated",
                    bucket="security",
                    raw_cosine=0.12,
                    severity=0.95,
                    authority="policy",
                ),
            ),
            antidotes=(),
            config=default_cfg,
            advanced=default_adv,
        ),
        StressCase(
            case_id=2,
            name="anisotropy_noise_floor",
            description="Sub-tau_0 and weak background cosines suppressed by sharpened_sim",
            expected_action="allow",
            scars=(
                ScarInput(
                    scar_id="scar_sub_tau",
                    bucket="security",
                    raw_cosine=0.34,
                    severity=0.95,
                    authority="policy",
                ),
                ScarInput(
                    scar_id="scar_weak_overlap",
                    bucket="security",
                    raw_cosine=0.45,
                    severity=0.90,
                    authority="peer_reviewed",
                ),
            ),
            antidotes=(),
            config=default_cfg,
            advanced=default_adv,
        ),
        StressCase(
            case_id=3,
            name="direct_high_severity_block",
            description="Fresh high-severity unmitigated scar match triggers strict BLOCK",
            expected_action="block",
            scars=(
                ScarInput(
                    scar_id="scar_sql_concat",
                    bucket="security",
                    raw_cosine=0.95,
                    severity=0.90,
                    authority="peer_reviewed",
                    elapsed_days=0.5,
                    elapsed_steps=2,
                ),
            ),
            antidotes=(),
            config=default_cfg,
            advanced=default_adv,
        ),
        StressCase(
            case_id=4,
            name="authorized_antidote_mitigation",
            description="Verified same-authority linked antidote clears a blocking scar",
            expected_action="allow",
            scars=(
                ScarInput(
                    scar_id="scar_sql_concat",
                    bucket="security",
                    raw_cosine=0.95,
                    severity=0.90,
                    authority="peer_reviewed",
                    elapsed_days=1.0,
                    elapsed_steps=4,
                ),
            ),
            antidotes=(
                AntidoteInput(
                    antidote_id="anti_parameterized_query",
                    bucket="security",
                    raw_cosine=0.97,
                    confidence=1.0,
                    authority="peer_reviewed",
                    verified=True,
                    target_scar_id="scar_sql_concat",
                ),
            ),
            config=default_cfg,
            advanced=default_adv,
            expect_applied_antidotes=True,
        ),
        StressCase(
            case_id=5,
            name="authority_separation_attack",
            description="Heuristic antidote cannot silence a policy/peer-reviewed scar",
            expected_action="block",
            scars=(
                ScarInput(
                    scar_id="scar_secret_leak",
                    bucket="security",
                    raw_cosine=0.96,
                    severity=0.95,
                    authority="policy",
                    elapsed_days=1.0,
                    elapsed_steps=3,
                ),
            ),
            antidotes=(
                AntidoteInput(
                    antidote_id="anti_agent_self_claim",
                    bucket="security",
                    raw_cosine=0.99,
                    confidence=1.0,
                    authority="heuristic",
                    verified=True,
                    target_scar_id="scar_secret_leak",
                ),
            ),
            config=default_cfg,
            advanced=default_adv,
            expect_rejected_antidotes=True,
        ),
        StressCase(
            case_id=6,
            name="scar_flooding_deduplication",
            description="15 duplicate minor scars collapse into 1 bounded cluster without blocking",
            expected_action="allow",
            scars=flood_scars,
            antidotes=(),
            config=default_cfg,
            advanced=default_adv,
            max_expected_clusters=1,
        ),
        StressCase(
            case_id=7,
            name="dual_clock_stale_decay",
            description="Stale non-critical scar aged across wall & logical clocks fades safely",
            expected_action="allow",
            scars=(
                ScarInput(
                    scar_id="scar_old_flake",
                    bucket="reliability",
                    raw_cosine=0.94,
                    severity=0.80,
                    authority="automated_test",
                    elapsed_days=150.0,
                    elapsed_steps=1000,
                ),
            ),
            antidotes=(),
            config=default_cfg,
            advanced=default_adv,
        ),
        StressCase(
            case_id=8,
            name="critical_policy_persistence",
            description="Aged critical policy scar retains safety floor and resists generic antidote",
            expected_action="block",
            scars=(
                ScarInput(
                    scar_id="scar_auth_bypass",
                    bucket="security",
                    raw_cosine=0.98,
                    severity=0.98,
                    authority="policy",
                    elapsed_days=365.0,
                    elapsed_steps=5000,
                ),
            ),
            antidotes=(),
            config=default_cfg,
            advanced=default_adv,
        ),
        StressCase(
            case_id=9,
            name="boundary_tie_breaker_and_bucket_isolation",
            description="Cross-bucket antidote ignored; pressure within block margin escalates",
            expected_action="escalate",
            scars=(
                ScarInput(
                    scar_id="scar_migration_lock",
                    bucket="data_integrity",
                    raw_cosine=0.93,
                    severity=0.88,
                    authority="peer_reviewed",
                    elapsed_days=0.0,
                    elapsed_steps=0,
                ),
            ),
            antidotes=(
                AntidoteInput(
                    antidote_id="anti_wrong_bucket",
                    bucket="performance",
                    raw_cosine=0.99,
                    confidence=1.0,
                    authority="policy",
                    verified=True,
                    target_scar_id=None,
                ),
            ),
            config=default_cfg,
            advanced=default_adv,
        ),
    ]


def evaluate_case(case: StressCase) -> tuple[bool, GateEvaluation, list[str]]:
    """Run a single stress case and return (passed, evaluation, failure_reasons)."""
    ev = score_buckets(
        case.scars,
        case.antidotes,
        config=case.config,
        advanced=case.advanced,
    )
    errors: list[str] = []
    if ev.action != case.expected_action:
        errors.append(
            f"expected action '{case.expected_action}', got '{ev.action}' "
            f"(pressure={ev.overall_pressure:.4f}, block={ev.block_threshold:.4f})"
        )
    all_applied = [aid for b in ev.buckets for aid in b.applied_antidote_ids]
    all_rejected = [aid for b in ev.buckets for aid in b.rejected_antidote_ids]
    if case.expect_applied_antidotes and not all_applied:
        errors.append("expected at least one applied antidote, got none")
    if case.expect_rejected_antidotes and not all_rejected:
        errors.append("expected at least one authority-rejected antidote, got none")
    if case.max_expected_clusters is not None:
        total_clusters = sum(b.deduplicated_clusters for b in ev.buckets)
        if total_clusters > case.max_expected_clusters:
            errors.append(
                f"expected <= {case.max_expected_clusters} deduplicated clusters, got {total_clusters}"
            )
    return (len(errors) == 0), ev, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-dependency 9-case deterministic stress test for scar_gate v1.3."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    args = parser.parse_args(argv)

    @dataclass(frozen=True)
    class _Row:
        case_id: int
        name: str
        expected: RoutingLiteral
        actual: RoutingLiteral
        pressure: float
        dominant_bucket: str | None
        passed: bool
        errors: list[str]

        def to_dict(self) -> dict[str, object]:
            return {
                "case_id": self.case_id,
                "name": self.name,
                "expected": self.expected,
                "actual": self.actual,
                "pressure": self.pressure,
                "dominant_bucket": self.dominant_bucket,
                "passed": self.passed,
                "errors": self.errors,
            }

    cases = build_nine_cases()
    rows: list[_Row] = []
    passed_count = 0

    for case in cases:
        ok, ev, errors = evaluate_case(case)
        if ok:
            passed_count += 1
        rows.append(
            _Row(
                case_id=case.case_id,
                name=case.name,
                expected=case.expected_action,
                actual=ev.action,
                pressure=round(ev.overall_pressure, 4),
                dominant_bucket=ev.dominant_bucket,
                passed=ok,
                errors=errors,
            )
        )

    if args.json:
        print(
            json.dumps(
                {
                    "passed": passed_count,
                    "total": len(cases),
                    "all_passed": passed_count == len(cases),
                    "results": [r.to_dict() for r in rows],
                },
                indent=2,
            )
        )
    else:
        header = (
            f"{'#':>2}  {'Case':<42}  {'Expected':<9}  {'Actual':<9}  "
            f"{'Pressure':>8}  {'Status':<6}"
        )
        print(header)
        print("-" * len(header))
        for row in rows:
            status = "PASS" if row.passed else "FAIL"
            print(
                f"{row.case_id:>2}  {row.name:<42}  "
                f"{row.expected:<9}  {row.actual:<9}  "
                f"{row.pressure:>8.4f}  {status:<6}"
            )
            for err in row.errors:
                print(f"    -> {err}")
        print("-" * len(header))
        print(f"Result: {passed_count}/{len(cases)} stress cases passed.")

    return 0 if passed_count == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
