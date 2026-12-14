"""Security, concurrency, and cache-coherency regression tests addressing external audit findings."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest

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

BASE_TIME = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_agent_view_and_writer_authority_ceiling_block_self_declared_policy(
    tmp_path: Path,
) -> None:
    """Finding #4: untrusted callers cannot self-declare POLICY authority to flip BLOCK to ALLOW."""
    log = HandoffLog(tmp_path / "auth.jsonl")
    admin_gate = ContextualGate(
        handoff_log=log,
        max_write_authority=AuthorityTier.POLICY,
    )
    admin_gate.record_scar(
        ScarRecord(
            scar_id="scar_pol_1",
            summary="Destructive prod table drop",
            failure_mode="data_loss",
            bucket="security",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            embedding=[1.0, 0.0, 0.0, 0.0],
            created_at=BASE_TIME,
        )
    )

    agent_gate = admin_gate.as_agent_view(allow_heuristic_scars=True)
    cand = CandidateArtifact(
        artifact_id="cand_1",
        content="drop prod table",
        embedding=[0.98, 0.199, 0.0, 0.0],
        created_at=BASE_TIME,
    )
    assert agent_gate.evaluate(cand).action == RoutingAction.BLOCK

    # Agent cannot record any antidote (even if it claims POLICY authority).
    with pytest.raises(PermissionError):
        agent_gate.record_antidote(
            AntidoteRecord(
                antidote_id="spoof_policy_antidote",
                summary="Fake policy override",
                mitigation="Self-declared safe",
                bucket="security",
                target_scar_id="scar_pol_1",
                authority=AuthorityTier.POLICY,
                verified=True,
                embedding=[1.0, 0.0, 0.0, 0.0],
                created_at=BASE_TIME,
            )
        )

    # Agent cannot record scars above HEURISTIC or retire POLICY scars or record human overrides.
    with pytest.raises(PermissionError):
        agent_gate.record_scar(
            ScarRecord(
                scar_id="spoof_policy_scar",
                summary="Escalated scar",
                failure_mode="fake",
                bucket="security",
                severity=0.5,
                authority=AuthorityTier.POLICY,
                embedding=[0.0, 1.0, 0.0, 0.0],
                created_at=BASE_TIME,
            )
        )
    with pytest.raises(PermissionError):
        agent_gate.retire_scar("scar_pol_1", authority=AuthorityTier.POLICY, reason="bypass")
    with pytest.raises(PermissionError):
        agent_gate.record_override("cand_1", RoutingAction.ALLOW, reason="self-approve")

    # Still strictly blocked after all rejected attempts.
    assert agent_gate.evaluate(cand).action == RoutingAction.BLOCK


def test_scar_id_immutability_and_authority_gated_retirement(tmp_path: Path) -> None:
    """Finding #5: re-recording an existing scar_id at low severity cannot silently overwrite it."""
    log = HandoffLog(tmp_path / "immutable.jsonl")
    gate = ContextualGate(handoff_log=log)

    original = ScarRecord(
        scar_id="scar_keep_me",
        summary="Production table drop",
        failure_mode="data_loss",
        bucket="security",
        severity=0.95,
        authority=AuthorityTier.POLICY,
        embedding=[1.0, 0.0, 0.0, 0.0],
        created_at=BASE_TIME,
    )
    gate.record_scar(original)

    # Direct overwrite via record_scar is rejected.
    downgraded = original.model_copy(update={"severity": 0.01})
    with pytest.raises(ValueError, match="immutable"):
        gate.record_scar(downgraded)

    # Even if a raw duplicate scar_recorded line is appended directly to the JSONL log,
    # first-write-wins replay preserves the original high-severity scar.
    log.append(HandoffEvent(event_type="scar_recorded", scar=downgraded))
    replayed_scars, _ = log.replay_state()
    assert replayed_scars["scar_keep_me"].severity == 0.95

    reloaded = ContextualGate(handoff_log=log)
    cand = CandidateArtifact(
        artifact_id="cand_check",
        content="prod table drop",
        embedding=[0.98, 0.199, 0.0, 0.0],
        created_at=BASE_TIME,
    )
    assert reloaded.evaluate(cand).action == RoutingAction.BLOCK

    # Lower-authority retirement is rejected both by gate and by replay.
    with pytest.raises(PermissionError):
        reloaded.retire_scar(
            "scar_keep_me",
            authority=AuthorityTier.PEER_REVIEWED,
            reason="insufficient rank",
        )
    log.append(
        HandoffEvent(
            event_type="scar_retired",
            target_id="scar_keep_me",
            retirement_authority=AuthorityTier.PEER_REVIEWED,
            retirement_reason="unauthorized raw tombstone",
        )
    )
    assert "scar_keep_me" in log.replay_state()[0]

    # Authorized POLICY retirement cleanly removes the scar and records an audit tombstone.
    reloaded.retire_scar(
        "scar_keep_me",
        authority=AuthorityTier.POLICY,
        reason="Superseded by database-level permission boundary",
    )
    assert reloaded.evaluate(cand).action == RoutingAction.ALLOW
    assert "scar_keep_me" not in log.replay_state()[0]
    assert log.verify_integrity()


def test_hmac_keyed_chain_and_external_anchor_detect_rewrite_and_truncation(
    tmp_path: Path,
) -> None:
    """Finding #6: keyed HMAC-SHA256 + external head anchor detects full rewrite and truncation."""
    log_path = tmp_path / "keyed.jsonl"
    secret_key = b"host-only-signing-secret-32bytes"
    log = HandoffLog(log_path, hmac_key=secret_key)

    e1 = log.append(HandoffEvent(event_type="gate_decision", artifact_id="a1", action=RoutingAction.ALLOW))
    e2 = log.append(HandoffEvent(event_type="gate_decision", artifact_id="a2", action=RoutingAction.BLOCK))
    assert e1.event_hash is not None and e2.event_hash is not None

    anchored_count, anchored_hash = log.head_state()
    assert anchored_count == 2
    assert log.verify_integrity(
        expected_head_hash=anchored_hash,
        min_event_count=anchored_count,
    )

    # Wrong key fails verification.
    wrong_key_log = HandoffLog(log_path, hmac_key=b"wrong-key")
    assert not wrong_key_log.verify_integrity()

    # Rewriting the file from scratch with unkeyed hashes fails keyed verification.
    rewritten_path = tmp_path / "rewritten.jsonl"
    unkeyed = HandoffLog(rewritten_path, hmac_key=None)
    unkeyed.append(HandoffEvent(event_type="gate_decision", artifact_id="a1", action=RoutingAction.ALLOW))
    unkeyed.append(HandoffEvent(event_type="gate_decision", artifact_id="a2", action=RoutingAction.ALLOW))
    assert not HandoffLog(rewritten_path, hmac_key=secret_key).verify_integrity()

    # Truncation / file deletion detected via min_event_count & expected_head_hash anchor.
    log_path.unlink()
    assert not log.verify_integrity(
        expected_head_hash=anchored_hash,
        min_event_count=anchored_count,
    )


def test_concurrent_writers_preserve_all_lines_and_chain_integrity(tmp_path: Path) -> None:
    """Finding #7: 4 concurrent writers appending 40 events each yield 160/160 valid lines."""
    log_path = tmp_path / "concurrent.jsonl"
    # Verify fsync defaults to True for crash durability.
    default_log = HandoffLog(log_path)
    assert default_log._fsync is True

    def writer(worker_id: int) -> None:
        # Use fsync=False in this concurrency stress test to keep CI fast while testing locks.
        local_log = HandoffLog(log_path, fsync=False)
        for idx in range(40):
            local_log.append(
                HandoffEvent(
                    event_type="gate_decision",
                    artifact_id=f"w{worker_id}_{idx}",
                    action=RoutingAction.ALLOW,
                )
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(writer, wid) for wid in range(4)]
        for fut in futures:
            fut.result()

    verifier = HandoffLog(log_path)
    events = verifier.read_all()
    assert len(events) == 160
    assert verifier.verify_integrity()


def test_partial_last_line_detected_and_recovered_on_startup(tmp_path: Path) -> None:
    """Finding #7: a truncated trailing line fails verify_integrity() and is recovered cleanly."""
    gate_dir = tmp_path / "crash_recovery"
    embedder = DeterministicHashEmbeddingProvider(dimension=32)

    gate = ContextualGate.from_directory(gate_dir, embedding_provider=embedder)
    gate.record_scar(
        ScarRecord(
            scar_id="scar_before_crash",
            summary="Production table drop without backup",
            failure_mode="data_loss",
            bucket="security",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            created_at=BASE_TIME,
        )
    )
    gate.close()

    # Simulate an abrupt mid-write crash leaving a partial JSON line at EOF.
    jsonl_path = gate_dir / "handoff.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write('{"event_id":"truncated_crash","event_type":"gate_deci')

    raw_log = HandoffLog(jsonl_path)
    assert not raw_log.verify_integrity()

    # Reopening via from_directory recovers the truncated tail cleanly without crashing.
    reopened = ContextualGate.from_directory(
        gate_dir,
        embedding_provider=embedder,
        recover_partial_tail=True,
    )
    assert reopened.handoff_log is not None
    assert reopened.handoff_log.verify_integrity()
    verdict = reopened.guard(
        "Production table drop without backup\ndata_loss",
        artifact_id="after_crash",
        now=BASE_TIME,
    )
    assert verdict.action == RoutingAction.BLOCK
    reopened.close()


def test_stale_cache_detected_by_head_hash_even_when_record_counts_match(
    tmp_path: Path,
) -> None:
    """Finding #8: from_directory detects stale ChromaDB cache when counts match but log changed."""
    gate_dir = tmp_path / "stale_cache"
    gate = ContextualGate.from_directory(gate_dir, use_vector_store=True)

    # Record scar A (blocking on vector [1, 0, 0, 0]).
    gate.record_scar(
        ScarRecord(
            scar_id="scar_a",
            summary="Old boundary A",
            failure_mode="mode_a",
            bucket="security",
            severity=0.95,
            authority=AuthorityTier.POLICY,
            embedding=[1.0, 0.0, 0.0, 0.0],
            created_at=BASE_TIME,
        )
    )
    cand_a = CandidateArtifact(
        artifact_id="cand_a",
        content="matches scar A",
        embedding=[0.98, 0.199, 0.0, 0.0],
        created_at=BASE_TIME,
    )
    assert gate.evaluate(cand_a).action == RoutingAction.BLOCK
    gate.close()

    # Mutate handoff.jsonl directly (bypassing ChromaDB): retire scar_a and add scar_b on an
    # orthogonal vector. Active scar count stays 1 == 1, so a count-only check would miss it!
    log = HandoffLog(gate_dir / "handoff.jsonl")
    log.append(
        HandoffEvent(
            event_type="scar_retired",
            target_id="scar_a",
            retirement_authority=AuthorityTier.POLICY,
            retirement_reason="replaced by scar_b",
        )
    )
    log.append(
        HandoffEvent(
            event_type="scar_recorded",
            scar=ScarRecord(
                scar_id="scar_b",
                summary="Orthogonal boundary B",
                failure_mode="mode_b",
                bucket="security",
                severity=0.95,
                authority=AuthorityTier.POLICY,
                embedding=[0.0, 0.0, 1.0, 0.0],
                created_at=BASE_TIME,
            ),
        )
    )

    reopened = ContextualGate.from_directory(gate_dir, use_vector_store=True)
    # Cache MUST have re-indexed from head_hash mismatch: cand_a is now ALLOW, not stale BLOCK!
    assert reopened.evaluate(cand_a).action == RoutingAction.ALLOW
    reopened.close()
