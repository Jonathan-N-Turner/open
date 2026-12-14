"""Ephemeral ChromaDB partition filtering and JSONL zero-amnesia re-index tests."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import chromadb

from core.embeddings import DeterministicHashEmbeddingProvider
from core.handoff_log import HandoffLog
from core.schemas import (
    AntidoteRecord,
    AuthorityTier,
    CandidateArtifact,
    HandoffEvent,
    RoutingAction,
    ScarRecord,
)
from scar_gate import ContextualGate
from scar_gate.store import DerivedVectorStore

BASE_TIME = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _fresh_store() -> DerivedVectorStore:
    # EphemeralClient with isolated tenant/settings per test via wipe().
    client = chromadb.EphemeralClient()
    store = DerivedVectorStore(client=client)
    store.wipe()
    return store


def test_partition_filtering_isolates_namespaces_and_buckets() -> None:
    store = _fresh_store()

    scar_alpha_sec = ScarRecord(
        scar_id="scar_alpha_sec",
        summary="Alpha security boundary",
        failure_mode="alpha_sec_issue",
        bucket="security",
        namespace="project_alpha",
        severity=0.92,
        authority=AuthorityTier.POLICY,
        embedding=[1.0, 0.0, 0.0, 0.0],
        created_at=BASE_TIME,
    )
    scar_alpha_rel = ScarRecord(
        scar_id="scar_alpha_rel",
        summary="Alpha reliability boundary",
        failure_mode="alpha_rel_issue",
        bucket="reliability",
        namespace="project_alpha",
        severity=0.80,
        authority=AuthorityTier.AUTOMATED_TEST,
        embedding=[0.99, 0.14, 0.0, 0.0],
        created_at=BASE_TIME,
    )
    scar_beta_sec = ScarRecord(
        scar_id="scar_beta_sec",
        summary="Beta security boundary",
        failure_mode="beta_sec_issue",
        bucket="security",
        namespace="project_beta",
        severity=0.95,
        authority=AuthorityTier.POLICY,
        embedding=[1.0, 0.0, 0.0, 0.0],
        created_at=BASE_TIME,
    )
    anti_alpha = AntidoteRecord(
        antidote_id="anti_alpha",
        summary="Alpha verified mitigation",
        mitigation="Apply parameter binding",
        bucket="security",
        namespace="project_alpha",
        target_scar_id="scar_alpha_sec",
        authority=AuthorityTier.POLICY,
        embedding=[1.0, 0.0, 0.0, 0.0],
        created_at=BASE_TIME,
    )

    store.upsert_scar(scar_alpha_sec)
    store.upsert_scar(scar_alpha_rel)
    store.upsert_scar(scar_beta_sec)
    store.upsert_antidote(anti_alpha)
    store.upsert_knowledge(
        doc_id="know_alpha_1",
        text="General coding guide for project alpha",
        embedding=[1.0, 0.0, 0.0, 0.0],
        namespace="project_alpha",
        bucket="security",
    )

    assert store.scars_prior_count == 3
    assert store.knowledge_live_count == 2

    # Namespace isolation: project_beta query never sees project_alpha scars.
    beta_hits = store.query_scars([1.0, 0.0, 0.0, 0.0], namespace="project_beta")
    assert [s.scar_id for s, _ in beta_hits] == ["scar_beta_sec"]

    # Bucket partition filter inside project_alpha.
    alpha_sec_hits = store.query_scars(
        [1.0, 0.0, 0.0, 0.0],
        namespace="project_alpha",
        bucket="security",
    )
    assert [s.scar_id for s, _ in alpha_sec_hits] == ["scar_alpha_sec"]

    # query_antidotes ignores plain knowledge docs and respects namespace isolation.
    alpha_antis = store.query_antidotes([1.0, 0.0, 0.0, 0.0], namespace="project_alpha")
    assert [a.antidote_id for a, _ in alpha_antis] == ["anti_alpha"]
    beta_antis = store.query_antidotes([1.0, 0.0, 0.0, 0.0], namespace="project_beta")
    assert beta_antis == []


def test_zero_amnesia_wipe_and_jsonl_reindex_preserves_exact_routing(tmp_path: Path) -> None:
    log = HandoffLog(tmp_path / "audit.jsonl")
    store = _fresh_store()

    gate_before = ContextualGate(
        tau_0=0.35,
        sensitivity=0.50,
        half_life_days=30.0,
        handoff_log=log,
        store=store,
    )

    gate_before.record_scar(
        ScarRecord(
            scar_id="scar_unmitigated",
            summary="Dangerous raw shell execution",
            failure_mode="shell_injection",
            bucket="security",
            namespace="svc_api",
            severity=0.94,
            authority=AuthorityTier.POLICY,
            embedding=[1.0, 0.0, 0.0, 0.0],
            created_at=BASE_TIME,
            logical_step=1,
        )
    )
    gate_before.record_scar(
        ScarRecord(
            scar_id="scar_mitigated",
            summary="Unbounded batch delete without pagination",
            failure_mode="unbounded_delete",
            bucket="data_integrity",
            namespace="svc_api",
            severity=0.90,
            authority=AuthorityTier.PEER_REVIEWED,
            embedding=[0.0, 1.0, 0.0, 0.0],
            created_at=BASE_TIME,
            logical_step=1,
        )
    )
    gate_before.record_antidote(
        AntidoteRecord(
            antidote_id="anti_batched_delete",
            summary="Chunked delete with explicit LIMIT",
            mitigation="Delete in batches of 500 rows with cursor pagination",
            bucket="data_integrity",
            namespace="svc_api",
            target_scar_id="scar_mitigated",
            confidence=1.0,
            authority=AuthorityTier.PEER_REVIEWED,
            verified=True,
            embedding=[0.0, 1.0, 0.0, 0.0],
            created_at=BASE_TIME,
            logical_step=1,
        )
    )

    cand_blocked = CandidateArtifact(
        artifact_id="cand_shell",
        content="subprocess shell=True command",
        embedding=[0.97, 0.243, 0.0, 0.0],
        namespace="svc_api",
        created_at=BASE_TIME,
        logical_step=2,
    )
    cand_cleared = CandidateArtifact(
        artifact_id="cand_delete_fixed",
        content="batched cursor delete LIMIT 500",
        embedding=[0.0, 0.99, 0.141, 0.0],
        namespace="svc_api",
        created_at=BASE_TIME,
        logical_step=2,
    )

    res_blocked_before = gate_before.evaluate(cand_blocked)
    res_cleared_before = gate_before.evaluate(cand_cleared)
    assert res_blocked_before.action == RoutingAction.BLOCK
    assert res_cleared_before.action == RoutingAction.ALLOW

    # Simulate total vector cache loss / destruction.
    store.wipe()
    assert store.scars_prior_count == 0
    assert store.knowledge_live_count == 0

    # Rebuild derived ChromaDB collections purely from the immutable JSONL HandoffLog.
    stats = store.reindex_from_handoff_log(log)
    assert stats.scars_indexed == 2
    assert stats.antidotes_indexed == 1
    assert stats.embeddings_computed == 0
    assert store.scars_prior_count == 2
    assert store.knowledge_live_count == 1

    # Fresh gate instance attached to the rebuilt store must yield identical decisions.
    gate_after = ContextualGate(
        tau_0=0.35,
        sensitivity=0.50,
        half_life_days=30.0,
        handoff_log=log,
        store=store,
    )
    res_blocked_after = gate_after.evaluate(cand_blocked)
    res_cleared_after = gate_after.evaluate(cand_cleared)

    assert res_blocked_after.action == res_blocked_before.action
    assert res_cleared_after.action == res_cleared_before.action
    assert math.isclose(
        res_blocked_after.overall_pressure or 0.0,
        res_blocked_before.overall_pressure or 0.0,
        abs_tol=1e-6,
    )
    assert math.isclose(
        res_cleared_after.overall_pressure or 0.0,
        res_cleared_before.overall_pressure or 0.0,
        abs_tol=1e-6,
    )
    assert log.verify_integrity()


def test_reindex_recomputes_missing_embeddings_with_provider(tmp_path: Path) -> None:
    log = HandoffLog(tmp_path / "no_embed.jsonl")
    log.append(
        HandoffEvent(
            event_type="scar_recorded",
            namespace="reembed_ns",
            scar=ScarRecord(
                scar_id="scar_text_only",
                summary="Unvalidated redirect target URL",
                failure_mode="open_redirect",
                bucket="security",
                namespace="reembed_ns",
                severity=0.90,
                authority=AuthorityTier.PEER_REVIEWED,
                embedding=None,
                created_at=BASE_TIME,
            ),
        )
    )

    store = _fresh_store()
    embedder = DeterministicHashEmbeddingProvider(dimension=32)
    stats = store.reindex_from_handoff_log(log, embedding_provider=embedder)

    assert stats.scars_indexed == 1
    assert stats.embeddings_computed == 1
    assert store.scars_prior_count == 1

    query_vec = embedder.embed("Unvalidated redirect target URL\nopen_redirect")
    hits = store.query_scars(query_vec, namespace="reembed_ns")
    assert len(hits) == 1
    assert hits[0][0].scar_id == "scar_text_only"
    assert math.isclose(hits[0][1], 1.0, abs_tol=1e-6)


def test_from_directory_auto_rebuilds_deleted_cache_and_formats_feedback(tmp_path: Path) -> None:
    import shutil

    embedder = DeterministicHashEmbeddingProvider(dimension=64)
    gate_dir = tmp_path / "gate_workspace"

    gate = ContextualGate.from_directory(
        gate_dir,
        embedding_provider=embedder,
    )
    gate.record_scar(
        ScarRecord(
            scar_id="scar_eval_exec",
            summary="Untrusted input passed to eval()",
            failure_mode="arbitrary_code_execution",
            bucket="security",
            namespace="harness_ns",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            created_at=BASE_TIME,
        )
    )
    gate.record_antidote(
        AntidoteRecord(
            antidote_id="anti_ast_literal_eval",
            summary="Use ast.literal_eval for structured literals",
            mitigation="Replace eval() with ast.literal_eval() or explicit JSON parsing",
            bucket="security",
            namespace="harness_ns",
            target_scar_id="scar_eval_exec",
            authority=AuthorityTier.POLICY,
            verified=True,
            created_at=BASE_TIME,
        )
    )

    first = gate.guard(
        "Untrusted input passed to eval()\narbitrary_code_execution",
        artifact_id="attempt_1",
        namespace="harness_ns",
        now=BASE_TIME,
    )
    assert first.action == RoutingAction.BLOCK
    feedback = gate.format_feedback(first)
    assert "[SCAR_GATE BLOCK]" in feedback
    assert "scar_eval_exec" in feedback
    assert "anti_ast_literal_eval" in feedback

    # Delete the entire derived ChromaDB directory and reopen via from_directory().
    shutil.rmtree(gate_dir / "chroma_cache")
    reopened = ContextualGate.from_directory(
        gate_dir,
        embedding_provider=embedder,
    )
    assert reopened.store is not None
    assert reopened.store.scars_prior_count == 1
    assert reopened.store.knowledge_live_count == 1

    second = reopened.guard(
        "Untrusted input passed to eval()\narbitrary_code_execution",
        artifact_id="attempt_2",
        namespace="harness_ns",
        now=BASE_TIME,
    )
    assert second.action == RoutingAction.BLOCK
    assert reopened.handoff_log is not None
    assert reopened.handoff_log.verify_integrity()

    # Corrupt chroma.sqlite3 on disk and verify self-healing rebuild from JSONL.
    reopened.close()
    (gate_dir / "chroma_cache" / "chroma.sqlite3").write_bytes(b"corrupted-sqlite-header")
    healed = ContextualGate.from_directory(
        gate_dir,
        embedding_provider=embedder,
    )
    third = healed.guard(
        "Untrusted input passed to eval()\narbitrary_code_execution",
        artifact_id="attempt_3",
        namespace="harness_ns",
        now=BASE_TIME,
    )
    assert third.action == RoutingAction.BLOCK
    healed.close()


