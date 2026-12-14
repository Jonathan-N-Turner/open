#!/usr/bin/env python3
"""Unpack practical boundary guarantees for scar_gate v1.3.

Demonstrates with real assertions:
1. Seeding scars from postmortem history across all 4 authority tiers.
2. Authority separation: HEURISTIC and PEER_REVIEWED antidotes cannot clear a
   POLICY scar; only a verified POLICY antidote can.
3. Dual-clock decay: aged non-critical scars fade to ALLOW while aged critical
   POLICY scars hold their safety floor and keep blocking.
4. Multi-bucket isolation: a POLICY antidote in 'security' cannot attenuate a
   scar in 'data_integrity'.

Runs offline by default using DeterministicHashEmbeddingProvider (lexically
aligned payloads), or semantically against local Ollama via --ollama.

Usage:
    python3 examples/unpack_boundaries.py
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
    OllamaEmbeddingAdapter,
)
from core.handoff_log import HandoffLog  # noqa: E402
from core.schemas import (  # noqa: E402
    AntidoteRecord,
    AuthorityTier,
    CandidateArtifact,
    HandoffEvent,
    RoutingAction,
    ScarRecord,
)
from scar_gate import ContextualGate  # noqa: E402


def _fmt_verdict(event: HandoffEvent) -> str:
    action = event.action.value.upper() if event.action is not None else "UNKNOWN"
    pressure = event.overall_pressure if event.overall_pressure is not None else 0.0
    bucket = event.dominant_bucket or "none"
    return f"{action} (pressure={pressure:.3f}, bucket={bucket})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Demonstrate seeding, authority separation, dual-clock decay, and bucket isolation."
    )
    parser.add_argument(
        "--ollama",
        default=None,
        help="Optional local Ollama model for semantic embeddings (e.g. nomic-embed-text).",
    )
    args = parser.parse_args(argv)

    embedder: EmbeddingProvider
    if args.ollama:
        embedder = OllamaEmbeddingAdapter(model=args.ollama)
        mode_note = f"semantic Ollama ({args.ollama})"
    else:
        embedder = DeterministicHashEmbeddingProvider(dimension=128)
        mode_note = "offline DeterministicHashEmbeddingProvider (lexical)"

    print(f"=== scar_gate unpack [{mode_note}] ===\n")

    now = datetime.now(timezone.utc)
    aged = now - timedelta(days=120)

    with tempfile.TemporaryDirectory(prefix="open_unpack_") as tmp_dir:
        log = HandoffLog(Path(tmp_dir) / "handoff.jsonl")
        gate = ContextualGate(
            tau_0=0.35,
            sensitivity=0.50,
            half_life_days=14.0,
            handoff_log=log,
            embedding_provider=embedder,
        )

        # --- 1. Seed from postmortem history across authority tiers & ages ---
        print("1. Seeding 5 scars across authority tiers, severities, and ages")

        secret_pattern = "Hard-coded API key secret api_key = 'sk-live-12345' committed in source"
        old_sql_pattern = "SQL query built by string concatenation SELECT * FROM users WHERE id = user_id"
        old_auth_pattern = "Skip JWT signature verification on admin route auth_bypass"
        null_pattern = "Missing null check before field access response.optional_field.upper()"

        gate.record_scar(
            ScarRecord(
                scar_id="policy_no_raw_secrets",
                summary=secret_pattern,
                failure_mode="Secrets committed to git and exposed in logs or CI",
                bucket="security",
                severity=0.95,
                authority=AuthorityTier.POLICY,
                created_at=now - timedelta(days=1),
                logical_step=95,
            )
        )
        gate.record_scar(
            ScarRecord(
                scar_id="peer_old_sql_concat",
                summary=old_sql_pattern,
                failure_mode="Legacy SQL string concatenation incident",
                bucket="security",
                severity=0.78,
                authority=AuthorityTier.PEER_REVIEWED,
                created_at=aged,
                logical_step=0,
            )
        )
        gate.record_scar(
            ScarRecord(
                scar_id="policy_old_auth_bypass",
                summary=old_auth_pattern,
                failure_mode="Critical authentication signature check bypassed",
                bucket="security",
                severity=0.96,
                authority=AuthorityTier.POLICY,
                created_at=aged,
                logical_step=0,
            )
        )
        gate.record_scar(
            ScarRecord(
                scar_id="test_missing_null_check",
                summary=null_pattern,
                failure_mode="AttributeError on optional response field without guard",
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
                summary="Excessive debug logging in hot path",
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

        secret_proposal = CandidateArtifact(
            artifact_id="prop_secret",
            content=f"{secret_pattern}\nSecrets committed to git and exposed in logs or CI",
            logical_step=100,
            created_at=now,
        )

        d1 = gate.evaluate(secret_proposal)
        print(f"   Raw proposal                   -> {_fmt_verdict(d1)}")
        assert d1.action == RoutingAction.BLOCK

        # Heuristic self-attestation (rank 1 < rank 4) -> rejected.
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="self_claim_safe",
                summary=secret_pattern,
                mitigation="Secrets committed to git and exposed in logs or CI",
                bucket="security",
                target_scar_id="policy_no_raw_secrets",
                authority=AuthorityTier.HEURISTIC,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d2 = gate.evaluate(secret_proposal)
        rejected_2 = d2.bucket_breakdowns[0].rejected_antidote_ids if d2.bucket_breakdowns else []
        print(f"   After HEURISTIC self-claim     -> {_fmt_verdict(d2)} rejected={rejected_2}")
        assert d2.action == RoutingAction.BLOCK
        assert "self_claim_safe" in rejected_2

        # Peer-reviewed antidote (rank 3 < rank 4) -> still rejected against POLICY scar!
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="peer_workaround",
                summary=secret_pattern,
                mitigation="Secrets committed to git and exposed in logs or CI",
                bucket="security",
                target_scar_id="policy_no_raw_secrets",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d3 = gate.evaluate(secret_proposal)
        rejected_3 = d3.bucket_breakdowns[0].rejected_antidote_ids if d3.bucket_breakdowns else []
        print(f"   After PEER_REVIEWED override   -> {_fmt_verdict(d3)} rejected={rejected_3}")
        assert d3.action == RoutingAction.BLOCK
        assert "peer_workaround" in rejected_3

        # Verified POLICY-tier linked antidote (rank 4 >= rank 4) -> clears boundary.
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="policy_env_var",
                summary=secret_pattern,
                mitigation="Secrets committed to git and exposed in logs or CI",
                bucket="security",
                target_scar_id="policy_no_raw_secrets",
                authority=AuthorityTier.POLICY,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d4 = gate.evaluate(secret_proposal)
        applied_4 = d4.bucket_breakdowns[0].applied_antidote_ids if d4.bucket_breakdowns else []
        print(f"   After verified POLICY antidote -> {_fmt_verdict(d4)} applied={applied_4}\n")
        assert d4.action == RoutingAction.ALLOW
        assert "policy_env_var" in applied_4

        # --- 3. Dual-clock decay: aged non-critical vs. aged critical ---
        print("3. Dual-clock decay (120 days + 600 steps elapsed)")

        d_old_noncrit = gate.evaluate(
            CandidateArtifact(
                artifact_id="prop_old_sql",
                content=f"{old_sql_pattern}\nLegacy SQL string concatenation incident",
                logical_step=600,
                created_at=now,
            )
        )
        print(f"   Aged non-critical scar (0.78)  -> {_fmt_verdict(d_old_noncrit)}")
        assert d_old_noncrit.action == RoutingAction.ALLOW

        d_old_crit = gate.evaluate(
            CandidateArtifact(
                artifact_id="prop_old_auth",
                content=f"{old_auth_pattern}\nCritical authentication signature check bypassed",
                logical_step=600,
                created_at=now,
            )
        )
        print(f"   Aged critical POLICY (0.96)    -> {_fmt_verdict(d_old_crit)}\n")
        assert d_old_crit.action == RoutingAction.BLOCK

        # --- 4. Multi-bucket isolation ---
        print("4. Multi-bucket isolation ('security' antidote cannot clear 'data_integrity')")

        null_proposal = CandidateArtifact(
            artifact_id="prop_null",
            content=f"{null_pattern}\nAttributeError on optional response field without guard",
            logical_step=100,
            created_at=now,
        )
        # Register a high-authority antidote in the WRONG bucket ('security').
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="wrong_bucket_security_antidote",
                summary=null_pattern,
                mitigation="AttributeError on optional response field without guard",
                bucket="security",
                target_scar_id=None,
                authority=AuthorityTier.POLICY,
                verified=True,
                created_at=now,
                logical_step=100,
            )
        )
        d_null = gate.evaluate(null_proposal)
        applied_null = (
            d_null.bucket_breakdowns[0].applied_antidote_ids if d_null.bucket_breakdowns else []
        )
        print(f"   data_integrity proposal        -> {_fmt_verdict(d_null)} applied={applied_null}\n")
        assert d_null.action == RoutingAction.BLOCK
        assert d_null.dominant_bucket == "data_integrity"
        assert applied_null == []

        assert log.verify_integrity()
        print(
            f"=== All assertions passed. HandoffLog recorded {len(log.read_all())} "
            "hash-chained events (integrity verified). ==="
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
