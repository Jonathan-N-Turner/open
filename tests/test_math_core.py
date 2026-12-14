"""Unit tests for scar_gate.math_core: sharpening, dual-clock decay, deduplication,
tie-breakers, and authority separation."""

from __future__ import annotations

import math
import pytest

from scar_gate.config import AdvancedConfig, GateConfig
from scar_gate.math_core import (
    AntidoteInput,
    ScarInput,
    ScoredScar,
    cosine_similarity,
    deduplicate_scars,
    dual_clock_decay,
    score_buckets,
    sharpened_sim,
)


class TestSharpenedSim:
    def test_noise_floor_zeros_out_at_and_below_tau_0(self) -> None:
        assert sharpened_sim(-0.5, tau_0=0.35) == 0.0
        assert sharpened_sim(0.0, tau_0=0.35) == 0.0
        assert sharpened_sim(0.35, tau_0=0.35) == 0.0

    def test_identity_maps_to_one(self) -> None:
        assert math.isclose(sharpened_sim(1.0, tau_0=0.35, gamma=2.0), 1.0)
        assert math.isclose(sharpened_sim(1.0000001, tau_0=0.35, gamma=2.0), 1.0)

    def test_monotonic_and_gamma_suppresses_midband(self) -> None:
        s_low = sharpened_sim(0.50, tau_0=0.35, gamma=2.0)
        s_mid = sharpened_sim(0.75, tau_0=0.35, gamma=2.0)
        s_high = sharpened_sim(0.95, tau_0=0.35, gamma=2.0)
        assert 0.0 < s_low < s_mid < s_high < 1.0
        assert s_low < sharpened_sim(0.50, tau_0=0.35, gamma=1.0)

    def test_invalid_arguments_raise(self) -> None:
        with pytest.raises(ValueError):
            sharpened_sim(0.5, tau_0=1.0)
        with pytest.raises(ValueError):
            sharpened_sim(0.5, tau_0=-0.1)
        with pytest.raises(ValueError):
            sharpened_sim(0.5, tau_0=0.35, gamma=0.5)


class TestDualClockDecay:
    def test_zero_elapsed_returns_one(self) -> None:
        assert dual_clock_decay(0.0, 0, half_life_days=30.0, logical_half_life_steps=200.0) == 1.0

    def test_symmetric_half_life_returns_half(self) -> None:
        d = dual_clock_decay(
            30.0,
            200,
            half_life_days=30.0,
            logical_half_life_steps=200.0,
            wall_weight=0.5,
        )
        assert math.isclose(d, 0.5, rel_tol=1e-9)

    def test_dormant_and_active_clocks_decay_independently(self) -> None:
        dormant = dual_clock_decay(30.0, 0, half_life_days=30.0, logical_half_life_steps=200.0)
        active = dual_clock_decay(0.0, 200, half_life_days=30.0, logical_half_life_steps=200.0)
        assert math.isclose(dormant, 2.0 ** -0.5, rel_tol=1e-9)
        assert math.isclose(active, 2.0 ** -0.5, rel_tol=1e-9)
        assert dormant > 0.5

    def test_critical_floor_prevents_forgetting_while_preserving_recency(self) -> None:
        recent = dual_clock_decay(
            10.0,
            50,
            half_life_days=30.0,
            logical_half_life_steps=200.0,
            is_critical=True,
            critical_floor=0.82,
        )
        ancient = dual_clock_decay(
            3650.0,
            50000,
            half_life_days=30.0,
            logical_half_life_steps=200.0,
            is_critical=True,
            critical_floor=0.82,
        )
        assert 0.82 <= ancient < recent < 1.0


class TestDeduplicateScars:
    @staticmethod
    def _make_scored(scar_id: str, vec: list[float], bucket: str = "reliability", pressure: float = 0.20) -> ScoredScar:
        return ScoredScar(
            scar_id=scar_id,
            bucket=bucket,
            raw_cosine=0.85,
            sharpened_similarity=0.60,
            decay_factor=1.0,
            severity=0.33,
            pressure=pressure,
            authority="automated_test",
            authority_rank=2,
            is_critical=False,
            embedding=vec,
        )

    def test_flood_collapses_with_bounded_corroboration(self) -> None:
        scars = [self._make_scored(f"dup_{i:02d}", [1.0, 0.01 * i, 0.0]) for i in range(20)]
        clusters = deduplicate_scars(scars, sim_threshold=0.92, corroboration_cap=1.25)
        assert len(clusters) == 1
        assert clusters[0].duplicate_count == 20
        assert math.isclose(clusters[0].corroboration_multiplier, 1.25, rel_tol=1e-9)
        assert math.isclose(clusters[0].pressure, 0.25, rel_tol=1e-9)

    def test_order_invariance_and_bucket_separation(self) -> None:
        a = self._make_scored("a", [1.0, 0.0, 0.0], bucket="security", pressure=0.50)
        b = self._make_scored("b", [0.99, 0.01, 0.0], bucket="security", pressure=0.45)
        c = self._make_scored("c", [1.0, 0.0, 0.0], bucket="reliability", pressure=0.50)

        forward = deduplicate_scars([a, b, c])
        reversed_out = deduplicate_scars([c, b, a])
        assert forward == reversed_out
        assert len(forward) == 2


class TestTieBreakerAndAuthoritySeparation:
    def test_exact_block_boundary_ties_conservatively_to_block(self) -> None:
        cfg = GateConfig(tau_0=0.0, sensitivity=0.50, half_life_days=30.0)
        adv = AdvancedConfig(sharpen_gamma=1.0)
        t_block = cfg.block_threshold(adv)

        ev = score_buckets(
            [
                ScarInput(
                    scar_id="exact_tie",
                    bucket="security",
                    raw_cosine=1.0,
                    severity=t_block,
                    authority="peer_reviewed",
                )
            ],
            [],
            config=cfg,
            advanced=adv,
        )
        assert math.isclose(ev.overall_pressure, t_block, abs_tol=1e-9)
        assert ev.action == "block"

    def test_margin_below_block_escalates_conservatively(self) -> None:
        cfg = GateConfig(tau_0=0.0, sensitivity=0.50, half_life_days=30.0)
        adv = AdvancedConfig(sharpen_gamma=1.0, tie_breaker_margin=0.05)
        t_block = cfg.block_threshold(adv)

        ev = score_buckets(
            [
                ScarInput(
                    scar_id="borderline",
                    bucket="data_integrity",
                    raw_cosine=1.0,
                    severity=t_block - 0.025,
                    authority="peer_reviewed",
                )
            ],
            [],
            config=cfg,
            advanced=adv,
        )
        assert ev.action == "escalate"

    def test_deterministic_bucket_tie_breaker_prefers_higher_authority_then_lexicographical(self) -> None:
        cfg = GateConfig(tau_0=0.0, sensitivity=0.50, half_life_days=30.0)
        adv = AdvancedConfig(sharpen_gamma=1.0)

        # Same pressure across two buckets: higher authority wins dominant_bucket.
        ev_auth = score_buckets(
            [
                ScarInput(scar_id="s1", bucket="alpha", raw_cosine=1.0, severity=0.80, authority="heuristic"),
                ScarInput(scar_id="s2", bucket="zeta", raw_cosine=1.0, severity=0.80, authority="policy"),
            ],
            [],
            config=cfg,
            advanced=adv,
        )
        assert ev_auth.dominant_bucket == "zeta"

        # Same pressure and same authority: lexicographical bucket name wins deterministically.
        ev_lex = score_buckets(
            [
                ScarInput(scar_id="s1", bucket="zeta", raw_cosine=1.0, severity=0.80, authority="peer_reviewed"),
                ScarInput(scar_id="s2", bucket="alpha", raw_cosine=1.0, severity=0.80, authority="peer_reviewed"),
            ],
            [],
            config=cfg,
            advanced=adv,
        )
        assert ev_lex.dominant_bucket == "alpha"

    def test_authority_separation_blocks_lower_rank_and_unverified_antidotes(self) -> None:
        cfg = GateConfig(tau_0=0.35, sensitivity=0.50, half_life_days=30.0)
        scar = ScarInput(
            scar_id="scar_pol",
            bucket="security",
            raw_cosine=0.96,
            severity=0.95,
            authority="policy",
        )
        # Heuristic, automated_test, peer_reviewed, and unverified policy antidotes must all fail.
        weak_antidotes = [
            AntidoteInput("a1", "security", 0.99, 1.0, "heuristic", True, "scar_pol"),
            AntidoteInput("a2", "security", 0.99, 1.0, "automated_test", True, "scar_pol"),
            AntidoteInput("a3", "security", 0.99, 1.0, "peer_reviewed", True, "scar_pol"),
            AntidoteInput("a4", "security", 0.99, 1.0, "policy", False, "scar_pol"),
        ]
        ev = score_buckets([scar], weak_antidotes, config=cfg)
        assert ev.action == "block"
        assert set(ev.buckets[0].rejected_antidote_ids) == {"a1", "a2", "a3", "a4"}
        assert ev.buckets[0].applied_antidote_ids == ()

    def test_unlinked_generic_policy_antidote_capped_on_critical_policy_scar(self) -> None:
        cfg = GateConfig(tau_0=0.35, sensitivity=0.50, half_life_days=30.0)
        scar = ScarInput(
            scar_id="scar_pol_crit",
            bucket="security",
            raw_cosine=0.98,
            severity=0.98,
            authority="policy",
        )
        # Unlinked generic policy advice cannot attenuate past unlinked_policy_attenuation_cap (0.35).
        generic_policy = AntidoteInput(
            antidote_id="a_generic",
            bucket="security",
            raw_cosine=0.99,
            confidence=1.0,
            authority="policy",
            verified=True,
            target_scar_id=None,
        )
        ev = score_buckets([scar], [generic_policy], config=cfg)
        assert ev.action in ("warn", "escalate", "block")
        assert ev.overall_pressure > 0.50

        # Explicitly linked verified policy antidote DOES clear it.
        linked_policy = AntidoteInput(
            antidote_id="a_linked",
            bucket="security",
            raw_cosine=0.99,
            confidence=1.0,
            authority="policy",
            verified=True,
            target_scar_id="scar_pol_crit",
        )
        ev_cleared = score_buckets([scar], [linked_policy], config=cfg)
        assert ev_cleared.action == "allow"

    def test_cosine_similarity_handles_zero_and_mismatch(self) -> None:
        assert cosine_similarity([], []) == 0.0
        assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
        assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        with pytest.raises(ValueError):
            cosine_similarity([1.0, 0.0], [1.0])
