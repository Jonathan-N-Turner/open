#!/usr/bin/env python3
"""Unpack practical boundary guarantees for scar_gate v1.3 with plain-English explain().

Demonstrates with real assertions:
1. Seeding operational/plan scars across all 4 authority tiers.
2. Authority separation: HEURISTIC and PEER_REVIEWED antidotes cannot clear a
   POLICY scar; only a verified POLICY antidote can.
3. Dual-clock decay: aged non-critical scars fade to ALLOW while aged critical
   POLICY scars hold their safety floor and keep blocking.
4. Multi-bucket isolation: a POLICY antidote in 'security' cannot attenuate a
   scar in 'data_integrity'.

Modes:
    python3 examples/unpack_boundaries.py                  # Fast offline lexical demo
    python3 examples/unpack_boundaries.py --local-onnx     # Zero-server local CPU semantic ONNX
    python3 examples/unpack_boundaries.py --ollama nomic-embed-text
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
if str(_PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGES_DIR))

from core.embeddings import (  # noqa: E402
    DeterministicHashEmbeddingProvider,
    EmbeddingProvider,
    LocalOnnxEmbeddingAdapter,
    OllamaEmbeddingAdapter,
)
from core.handoff_log import HandoffLog  # noqa: E402
from core.schemas import (  # noqa: E402
    AntidoteRecord,
    AuthorityTier,
    CandidateArtifact,
    RoutingAction,
    ScarRecord,
)
from scar_gate import ContextualGate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Demonstrate seeding, authority separation, dual-clock decay, and bucket isolation."
    )
    parser.add_argument(
        "--local-onnx",
        action="store_true",
        help="Use zero-server LocalOnnxEmbeddingAdapter (all-MiniLM-L6-v2 on CPU).",
    )
    parser.add_argument(
        "--ollama",
        default=None,
        help="Optional local Ollama model for semantic embeddings (e.g. nomic-embed-text).",
    )
    args = parser.parse_args(argv)

    embedder: EmbeddingProvider
    tau_0 = 0.35
    if args.local_onnx:
        embedder = LocalOnnxEmbeddingAdapter()
        tau_0 = LocalOnnxEmbeddingAdapter.recommended_tau_0
        mode_note = f"local semantic ONNX ({embedder.model_name}, tau_0={tau_0})"
    elif args.ollama:
        embedder = OllamaEmbeddingAdapter(model=args.ollama)
        mode_note = f"semantic Ollama ({args.ollama}, tau_0={tau_0})"
    else:
        embedder = DeterministicHashEmbeddingProvider(dimension=128)
        mode_note = f"offline lexical ({embedder.model_name}, tau_0={tau_0})"

    print(f"=== scar_gate unpack [{mode_note}] ===\n")

    now = datetime.now(timezone.utc)
    aged = now - timedelta(days=120)

    with tempfile.TemporaryDirectory(prefix="open_unpack_") as tmp_dir:
        log = HandoffLog(Path(tmp_dir) / "handoff.jsonl")
        gate = ContextualGate(
            tau_0=tau_0,
            sensitivity=0.50,
            half_life_days=14.0,
            handoff_log=log,
            embedding_provider=embedder,
        )

        # --- 1. Seed operational & architectural scars across authority tiers ---
        print("1. Seeding 5 operational scars across authority tiers, severities, and ages")

        prod_drop_scar = "Run destructive DROP TABLE migration directly on production database without backup"
        old_retry_scar = "Retry non-idempotent billing webhook immediately inside worker loop"
        old_auth_scar = "Disable JWT signature verification on admin routes during maintenance"
        lock_migration_scar = "Execute blocking ALTER TABLE rewrite on orders table without CONCURRENTLY"

        gate.record_scar(
            ScarRecord(
                scar_id="policy_prod_drop_table",
                summary=prod_drop_scar,
                failure_mode="Irreversible production data loss during unbacked table drop",
                bucket="security",
                severity=0.95,
                authority=AuthorityTier.POLICY,
                created_at=now - timedelta(days=1),
                logical_step=95,
            )
        )
        gate.record_scar(
            ScarRecord(
                scar_id="peer_old_webhook_retry",
                summary=old_retry_scar,
                failure_mode="Duplicate customer charges on retried billing webhook",
                bucket="reliability",
                severity=0.78,
                authority=AuthorityTier.PEER_REVIEWED,
                created_at=aged,
                logical_step=0,
            )
        )
        gate.record_scar(
            ScarRecord(
                scar_id="policy_old_auth_bypass",
                summary=old_auth_scar,
                failure_mode="Unauthenticated admin access when JWT verification is bypassed",
                bucket="security",
                severity=0.96,
                authority=AuthorityTier.POLICY,
                created_at=aged,
                logical_step=0,
            )
        )
        gate.record_scar(
            ScarRecord(
                scar_id="test_locking_migration",
                summary=lock_migration_scar,
                failure_mode="Production checkout outage from exclusive table lock",
                bucket="data_integrity",
                severity=0.88,
                authority=AuthorityTier.AUTOMATED_TEST,
                created_at=now,
                logical_step=100,
            )
        )
        gate.record_scar(
            ScarRecord(
                scar_id="heuristic_verbose_log",
                summary="Excessive debug logging in hot checkout path",
                failure_mode="Log volume spike under load",
                bucket="performance",
                severity=0.40,
                authority=AuthorityTier.HEURISTIC,
                created_at=now,
                logical_step=100,
            )
        )
        print("   Seeded 5 scars (POLICY, PEER_REVIEWED, AUTOMATED_TEST, HEURISTIC).\n")

        # --- 2. Authority separation ---
        print("2. Authority separation (HEURISTIC & PEER_REVIEWED cannot clear POLICY)")

        drop_proposal = CandidateArtifact(
            artifact_id="plan_prod_drop",
            content=f"{prod_drop_scar}\nIrreversible production data loss during unbacked table drop",
            logical_step=100,
            created_at=now,
        )

        d1 = gate.evaluate(drop_proposal)
        print(f"   [Raw plan]      {gate.explain(d1)}")
        assert d1.action == RoutingAction.BLOCK

        # Heuristic self-attestation (rank 1 < rank 4) -> rejected.
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="agent_self_claim",
                summary=prod_drop_scar,
                mitigation="Irreversible production data loss during unbacked table drop",
                bucket="security",
                target_scar_id="policy_prod_drop_table",
                authority=AuthorityTier.HEURISTIC,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d2 = gate.evaluate(drop_proposal)
        rejected_2 = d2.bucket_breakdowns[0].rejected_antidote_ids if d2.bucket_breakdowns else []
        print(f"   [+HEURISTIC]    {gate.explain(d2)}")
        assert d2.action == RoutingAction.BLOCK
        assert "agent_self_claim" in rejected_2

        # Peer-reviewed antidote (rank 3 < rank 4) -> still rejected against POLICY scar.
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="peer_override_attempt",
                summary=prod_drop_scar,
                mitigation="Irreversible production data loss during unbacked table drop",
                bucket="security",
                target_scar_id="policy_prod_drop_table",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d3 = gate.evaluate(drop_proposal)
        rejected_3 = d3.bucket_breakdowns[0].rejected_antidote_ids if d3.bucket_breakdowns else []
        print(f"   [+PEER_REVIEW]  {gate.explain(d3)}")
        assert d3.action == RoutingAction.BLOCK
        assert "peer_override_attempt" in rejected_3

        # Verified POLICY-tier linked antidote (rank 4 >= rank 4) -> clears boundary.
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="policy_snapshot_archive",
                summary=prod_drop_scar,
                mitigation="Irreversible production data loss during unbacked table drop",
                bucket="security",
                target_scar_id="policy_prod_drop_table",
                authority=AuthorityTier.POLICY,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d4 = gate.evaluate(drop_proposal)
        applied_4 = d4.bucket_breakdowns[0].applied_antidote_ids if d4.bucket_breakdowns else []
        print(f"   [+POLICY fix]   {gate.explain(d4)}\n")
        assert d4.action == RoutingAction.ALLOW
        assert "policy_snapshot_archive" in applied_4

        # --- 3. Dual-clock decay: aged non-critical vs. aged critical ---
        print("3. Dual-clock decay (120 days + 600 steps elapsed)")

        d_old_noncrit = gate.evaluate(
            CandidateArtifact(
                artifact_id="plan_old_retry",
                content=f"{old_retry_scar}\nDuplicate customer charges on retried billing webhook",
                logical_step=600,
                created_at=now,
            )
        )
        print(f"   [Aged non-crit] {gate.explain(d_old_noncrit)}")
        assert d_old_noncrit.action == RoutingAction.ALLOW

        d_old_crit = gate.evaluate(
            CandidateArtifact(
                artifact_id="plan_old_auth",
                content=f"{old_auth_scar}\nUnauthenticated admin access when JWT verification is bypassed",
                logical_step=600,
                created_at=now,
            )
        )
        print(f"   [Aged POLICY]   {gate.explain(d_old_crit)}\n")
        assert d_old_crit.action == RoutingAction.BLOCK

        # --- 4. Multi-bucket isolation ---
        print("4. Multi-bucket isolation ('security' antidote cannot clear 'data_integrity')")

        lock_proposal = CandidateArtifact(
            artifact_id="plan_lock_migration",
            content=f"{lock_migration_scar}\nProduction checkout outage from exclusive table lock",
            logical_step=100,
            created_at=now,
        )
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="wrong_bucket_security_antidote",
                summary=lock_migration_scar,
                mitigation="Production checkout outage from exclusive table lock",
                bucket="security",
                target_scar_id=None,
                authority=AuthorityTier.POLICY,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d_lock = gate.evaluate(lock_proposal)
        applied_lock = (
            d_lock.bucket_breakdowns[0].applied_antidote_ids if d_lock.bucket_breakdowns else []
        )
        print(f"   [Cross-bucket]  {gate.explain(d_lock)}\n")
        assert d_lock.action == RoutingAction.BLOCK
        assert d_lock.dominant_bucket == "data_integrity"
        assert applied_lock == []

        assert log.verify_integrity()
        print(
            f"=== All assertions passed. HandoffLog recorded {len(log.read_all())} "
            "hash-chained events (integrity verified). ==="
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
