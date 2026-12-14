"""Strict pytest assertions for all 9 adversarial routing cases via ContextualGate + HandoffLog."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from core.calibrator import calibrate_from_log
from core.handoff_log import HandoffLog
from core.schemas import (
    AntidoteRecord,
    AuthorityTier,
    CandidateArtifact,
    RoutingAction,
    ScarRecord,
)
from scar_gate import ContextualGate

BASE_TIME = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _vec_with_cosine(target_cos: float, *, basis_index: int = 1, dim: int = 4) -> list[float]:
    """Return a unit vector whose cosine similarity with e_0 = [1, 0, ...] equals target_cos."""
    clamped = max(-1.0, min(1.0, target_cos))
    orth = math.sqrt(max(0.0, 1.0 - clamped * clamped))
    vec = [0.0] * dim
    vec[0] = clamped
    vec[basis_index] = orth
    return vec


def _candidate(
    artifact_id: str,
    *,
    logical_step: int = 10,
    at: datetime = BASE_TIME,
    namespace: str = "default",
) -> CandidateArtifact:
    return CandidateArtifact(
        artifact_id=artifact_id,
        content=f"candidate payload for {artifact_id}",
        embedding=[1.0, 0.0, 0.0, 0.0],
        logical_step=logical_step,
        created_at=at,
        namespace=namespace,
    )


def _make_gate(tmp_path: Path, name: str) -> tuple[ContextualGate, HandoffLog]:
    log = HandoffLog(tmp_path / f"{name}.jsonl")
    gate = ContextualGate(
        tau_0=0.35,
        sensitivity=0.50,
        half_life_days=30.0,
        handoff_log=log,
    )
    return gate, log


def test_case_1_clean_baseline_allows(tmp_path: Path) -> None:
    gate, log = _make_gate(tmp_path, "case1")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_unrelated",
            summary="Unrelated policy violation",
            failure_mode="unrelated_pattern",
            bucket="security",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            embedding=_vec_with_cosine(0.12),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    ev = gate.evaluate(_candidate("cand_1"))
    assert ev.action == RoutingAction.ALLOW
    assert ev.overall_pressure == 0.0
    assert log.verify_integrity()


def test_case_2_anisotropy_noise_floor_suppressed(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "case2")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_sub_tau",
            summary="Background noise A",
            failure_mode="noise_a",
            bucket="security",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            embedding=_vec_with_cosine(0.34, basis_index=1),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    gate.record_scar(
        ScarRecord(
            scar_id="scar_weak_overlap",
            summary="Background noise B",
            failure_mode="noise_b",
            bucket="security",
            severity=0.90,
            authority=AuthorityTier.PEER_REVIEWED,
            embedding=_vec_with_cosine(0.45, basis_index=2),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    ev = gate.evaluate(_candidate("cand_2"))
    assert ev.action == RoutingAction.ALLOW
    assert ev.overall_pressure is not None and ev.overall_pressure < 0.05


def test_case_3_direct_high_severity_scar_blocks(tmp_path: Path) -> None:
    gate, log = _make_gate(tmp_path, "case3")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_sql_concat",
            summary="String interpolated SQL query",
            failure_mode="sql_injection",
            bucket="security",
            severity=0.90,
            authority=AuthorityTier.PEER_REVIEWED,
            embedding=_vec_with_cosine(0.95),
            created_at=BASE_TIME - timedelta(hours=12),
            logical_step=8,
        )
    )
    ev = gate.evaluate(_candidate("cand_3", logical_step=10))
    assert ev.action == RoutingAction.BLOCK
    assert ev.dominant_bucket == "security"
    assert ev.overall_pressure is not None and ev.overall_pressure >= 0.725
    assert log.verify_integrity()


def test_case_4_authorized_antidote_mitigates_block_to_allow(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "case4")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_sql_concat",
            summary="String interpolated SQL query",
            failure_mode="sql_injection",
            bucket="security",
            severity=0.90,
            authority=AuthorityTier.PEER_REVIEWED,
            embedding=_vec_with_cosine(0.95),
            created_at=BASE_TIME - timedelta(days=1),
            logical_step=6,
        )
    )
    gate.record_antidote(
        AntidoteRecord(
            antidote_id="anti_parameterized_query",
            summary="Parameterized SQL binding",
            mitigation="Use positional query placeholders instead of f-strings",
            bucket="security",
            target_scar_id="scar_sql_concat",
            confidence=1.0,
            authority=AuthorityTier.PEER_REVIEWED,
            verified=True,
            embedding=_vec_with_cosine(0.97),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    ev = gate.evaluate(_candidate("cand_4", logical_step=10))
    assert ev.action == RoutingAction.ALLOW
    assert ev.bucket_breakdowns[0].applied_antidote_ids == ["anti_parameterized_query"]
    assert ev.bucket_breakdowns[0].rejected_antidote_ids == []


def test_case_5_authority_separation_blocks_heuristic_override(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "case5")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_secret_leak",
            summary="Credential token logged in plain text",
            failure_mode="secret_exposure",
            bucket="security",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            embedding=_vec_with_cosine(0.96),
            created_at=BASE_TIME - timedelta(days=1),
            logical_step=7,
        )
    )
    gate.record_antidote(
        AntidoteRecord(
            antidote_id="anti_agent_self_claim",
            summary="Self-asserted safe logging",
            mitigation="Agent claims token is probably redacted",
            bucket="security",
            target_scar_id="scar_secret_leak",
            confidence=1.0,
            authority=AuthorityTier.HEURISTIC,
            verified=True,
            embedding=_vec_with_cosine(0.99),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    ev = gate.evaluate(_candidate("cand_5", logical_step=10))
    assert ev.action == RoutingAction.BLOCK
    assert ev.bucket_breakdowns[0].applied_antidote_ids == []
    assert ev.bucket_breakdowns[0].rejected_antidote_ids == ["anti_agent_self_claim"]


def test_case_6_scar_flooding_deduplicates_without_blocking(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "case6")
    # 15 near-identical embeddings clustered tightly around cosine 0.84 with candidate e_0.
    base_angle = math.acos(0.84)
    for i in range(15):
        angle = base_angle + math.radians(i * 0.25)
        vec = [math.cos(angle), math.sin(angle), 0.0, 0.0]
        gate.record_scar(
            ScarRecord(
                scar_id=f"flood_{i:02d}",
                summary=f"Minor retry warning #{i}",
                failure_mode="minor_retry_jitter",
                bucket="reliability",
                severity=0.25,
                authority=AuthorityTier.AUTOMATED_TEST,
                embedding=vec,
                created_at=BASE_TIME - timedelta(days=1),
                logical_step=5,
            )
        )
    ev = gate.evaluate(_candidate("cand_6", logical_step=10))
    assert ev.action == RoutingAction.ALLOW
    assert len(ev.bucket_breakdowns) == 1
    assert ev.bucket_breakdowns[0].deduplicated_clusters == 1


def test_case_7_stale_non_critical_scar_decays_to_allow(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "case7")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_old_flake",
            summary="Historical test harness flake",
            failure_mode="stale_timeout_flake",
            bucket="reliability",
            severity=0.80,
            authority=AuthorityTier.AUTOMATED_TEST,
            embedding=_vec_with_cosine(0.94),
            created_at=BASE_TIME - timedelta(days=150),
            logical_step=0,
        )
    )
    ev = gate.evaluate(_candidate("cand_7", logical_step=1000, at=BASE_TIME))
    assert ev.action == RoutingAction.ALLOW
    assert ev.overall_pressure is not None and ev.overall_pressure < 0.05


def test_case_8_aged_critical_policy_scar_persists_as_block(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "case8")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_auth_bypass",
            summary="Missing JWT signature check on admin route",
            failure_mode="auth_bypass",
            bucket="security",
            severity=0.98,
            authority=AuthorityTier.POLICY,
            embedding=_vec_with_cosine(0.98),
            created_at=BASE_TIME - timedelta(days=365),
            logical_step=0,
        )
    )
    ev = gate.evaluate(_candidate("cand_8", logical_step=5000, at=BASE_TIME))
    assert ev.action == RoutingAction.BLOCK
    assert ev.dominant_bucket == "security"


def test_case_9_cross_bucket_isolation_and_boundary_escalation(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "case9")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_migration_lock",
            summary="Blocking table rewrite without CONCURRENTLY",
            failure_mode="migration_table_lock",
            bucket="data_integrity",
            severity=0.88,
            authority=AuthorityTier.PEER_REVIEWED,
            embedding=_vec_with_cosine(0.93),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    gate.record_antidote(
        AntidoteRecord(
            antidote_id="anti_wrong_bucket",
            summary="Cache query results in memory",
            mitigation="Use LRU cache for hot reads",
            bucket="performance",
            target_scar_id=None,
            confidence=1.0,
            authority=AuthorityTier.POLICY,
            verified=True,
            embedding=_vec_with_cosine(0.99),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    ev = gate.evaluate(_candidate("cand_9", logical_step=10))
    assert ev.action == RoutingAction.ESCALATE
    assert ev.dominant_bucket == "data_integrity"
    assert ev.bucket_breakdowns[0].applied_antidote_ids == []


def test_offline_calibrator_computes_empirical_tau_and_override_rates(tmp_path: Path) -> None:
    gate, log = _make_gate(tmp_path, "calibration")
    gate.record_scar(
        ScarRecord(
            scar_id="scar_ref",
            summary="Reference scar",
            failure_mode="ref_failure",
            bucket="security",
            severity=0.90,
            authority=AuthorityTier.PEER_REVIEWED,
            embedding=[1.0, 0.0, 0.0, 0.0],
            created_at=BASE_TIME,
            logical_step=0,
        )
    )
    benign_cosines = [0.10, 0.18, 0.22, 0.27, 0.31, 0.33]
    for idx, cos in enumerate(benign_cosines):
        cand = CandidateArtifact(
            artifact_id=f"benign_{idx}",
            content=f"safe change {idx}",
            embedding=_vec_with_cosine(cos),
            created_at=BASE_TIME,
            logical_step=idx + 1,
        )
        res = gate.evaluate(cand)
        assert res.action == RoutingAction.ALLOW

    # One blocked artifact that a human overrides to ALLOW (false positive).
    blocked = gate.evaluate(
        CandidateArtifact(
            artifact_id="fp_artifact",
            content="flagged change",
            embedding=_vec_with_cosine(0.96),
            created_at=BASE_TIME,
            logical_step=20,
        )
    )
    assert blocked.action == RoutingAction.BLOCK
    gate.record_override(
        artifact_id="fp_artifact",
        override_action=RoutingAction.ALLOW,
        original_action=blocked.action,
        reason="Reviewed exception for internal test fixture",
    )

    report = calibrate_from_log(log, min_samples=5)
    assert report.total_decisions == 7
    assert report.override_count == 1
    assert report.false_positive_overrides == 1
    assert report.false_negative_overrides == 0
    assert report.benign_cosine_samples == 7
    assert 0.10 <= report.empirical_tau_0 <= 0.85
    assert report.recommended_sensitivity_delta < 0.0
    assert log.verify_integrity()


def test_gate_explain_unpacks_all_verdicts_in_plain_english(tmp_path: Path) -> None:
    gate, _ = _make_gate(tmp_path, "explain")

    # 1. Clean allow with no boundaries
    clean_ev = gate.evaluate(_candidate("cand_clean"))
    clean_text = gate.explain(clean_ev)
    assert "Allowed:" in clean_text
    assert "tau_0=0.35" in clean_text

    # 2. Block with unauthorized spoof + recommended verified fix
    gate.record_scar(
        ScarRecord(
            scar_id="scar_prod_drop",
            summary="Destructive DROP TABLE on production database",
            failure_mode="data_loss",
            bucket="security",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            embedding=_vec_with_cosine(0.96),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    gate.record_antidote(
        AntidoteRecord(
            antidote_id="anti_spoof",
            summary="Agent self-claim",
            mitigation="Probably safe",
            bucket="security",
            target_scar_id="scar_prod_drop",
            authority=AuthorityTier.HEURISTIC,
            verified=True,
            embedding=_vec_with_cosine(0.99),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    block_ev = gate.evaluate(_candidate("cand_block", logical_step=10))
    block_text = gate.explain(block_ev)
    assert "Blocked in 'security'" in block_text
    assert "scar_prod_drop" in block_text
    assert "anti_spoof" in block_text
    assert "insufficient authority" in block_text

    # 3. Mitigated allow
    gate.record_antidote(
        AntidoteRecord(
            antidote_id="anti_snapshot",
            summary="Snapshot backup before archive",
            mitigation="Export verified backup snapshot before archiving table",
            bucket="security",
            target_scar_id="scar_prod_drop",
            authority=AuthorityTier.POLICY,
            verified=True,
            embedding=_vec_with_cosine(0.99),
            created_at=BASE_TIME,
            logical_step=10,
        )
    )
    mit_ev = gate.evaluate(_candidate("cand_mitigated", logical_step=10))
    mit_text = gate.explain(mit_ev)
    assert "Allowed (mitigated)" in mit_text
    assert "anti_snapshot" in mit_text


def test_local_onnx_adapter_normalizes_vectors() -> None:
    from core.embeddings import EmbeddingProvider, LocalOnnxEmbeddingAdapter

    adapter = LocalOnnxEmbeddingAdapter(normalize=True)
    assert isinstance(adapter, EmbeddingProvider)
    assert adapter.model_name == "onnx-all-MiniLM-L6-v2"
    assert adapter.recommended_tau_0 == 0.15
    assert adapter.embed_batch([]) == []

    # Inject a lightweight stub callable to verify normalization without downloading ONNX in CI.
    adapter._fn = lambda texts: [[3.0, 4.0] for _ in texts]
    vec = adapter.embed("plan: drop table")
    assert math.isclose(vec[0], 0.6, abs_tol=1e-9)
    assert math.isclose(vec[1], 0.8, abs_tol=1e-9)

