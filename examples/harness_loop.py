#!/usr/bin/env python3
"""Plug-and-play agent harness loop wrapped by ContextualGate (v1.3).

Demonstrates the complete lifecycle inside an agent harness:
  propose -> gate.guard() -> route (ALLOW / WARN / ESCALATE / BLOCK)
  -> structured feedback retry -> zero-amnesia recovery -> offline calibration.

Usage:
    python3 examples/harness_loop.py
    python3 examples/harness_loop.py --ollama nomic-embed-text
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
if str(_PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGES_DIR))

from core.calibrator import calibrate_from_log  # noqa: E402
from core.embeddings import (  # noqa: E402
    DeterministicHashEmbeddingProvider,
    EmbeddingProvider,
    LocalOnnxEmbeddingAdapter,
    OllamaEmbeddingAdapter,
)
from core.schemas import (  # noqa: E402
    AntidoteRecord,
    AuthorityTier,
    HandoffEvent,
    RoutingAction,
    ScarRecord,
)
from scar_gate import ContextualGate  # noqa: E402


@dataclass(frozen=True)
class HarnessOutcome:
    """Result returned by :func:`run_guarded_loop`."""

    executed: bool
    attempts: int
    final_action: RoutingAction
    final_content: str
    output: str | None
    last_event: HandoffEvent


def run_guarded_loop(
    gate: ContextualGate,
    *,
    propose: Callable[[int, str | None], str],
    execute: Callable[[str], str],
    review: Callable[[str, str], bool] | None = None,
    namespace: str = "default",
    max_retries: int = 3,
    start_step: int = 1,
) -> HarnessOutcome:
    """Reusable plug-and-play wrapper for any agent propose/execute harness.

    - ``ALLOW``: executes immediately.
    - ``WARN``: executes with warning feedback attached.
    - ``ESCALATE``: calls ``review(candidate, feedback)`` and logs human override.
    - ``BLOCK``: feeds ``gate.format_feedback(event)`` back into ``propose`` for retry.
    """
    feedback: str | None = None
    last_content = ""
    last_event: HandoffEvent | None = None

    for attempt in range(1, max_retries + 1):
        candidate_text = propose(attempt, feedback)
        last_content = candidate_text
        event = gate.guard(
            candidate_text,
            artifact_id=f"attempt_{attempt}",
            namespace=namespace,
            logical_step=start_step + attempt,
        )
        last_event = event
        action = event.action or RoutingAction.BLOCK
        feedback = gate.format_feedback(event)

        if action in (RoutingAction.ALLOW, RoutingAction.WARN):
            result = execute(candidate_text)
            return HarnessOutcome(
                executed=True,
                attempts=attempt,
                final_action=action,
                final_content=candidate_text,
                output=result,
                last_event=event,
            )

        if action == RoutingAction.ESCALATE:
            approved = review(candidate_text, feedback) if review is not None else False
            override_action = RoutingAction.ALLOW if approved else RoutingAction.BLOCK
            gate.record_override(
                artifact_id=event.artifact_id or f"attempt_{attempt}",
                override_action=override_action,
                original_action=action,
                namespace=namespace,
                reason="Harness reviewer decision on escalated boundary",
            )
            if approved:
                return HarnessOutcome(
                    executed=True,
                    attempts=attempt,
                    final_action=RoutingAction.ALLOW,
                    final_content=candidate_text,
                    output=execute(candidate_text),
                    last_event=event,
                )
            # Reviewer rejected; continue retry loop with structured feedback.

    assert last_event is not None
    return HarnessOutcome(
        executed=False,
        attempts=max_retries,
        final_action=last_event.action or RoutingAction.BLOCK,
        final_content=last_content,
        output=None,
        last_event=last_event,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a self-contained plug-and-play scar_gate harness example."
    )
    parser.add_argument(
        "--local-onnx",
        action="store_true",
        help="Use zero-server LocalOnnxEmbeddingAdapter (all-MiniLM-L6-v2 on CPU).",
    )
    parser.add_argument(
        "--ollama",
        default=None,
        help="Optional local Ollama embedding model name (e.g. nomic-embed-text).",
    )
    args = parser.parse_args(argv)

    embedder: EmbeddingProvider
    tau_0 = 0.35
    if args.local_onnx:
        embedder = LocalOnnxEmbeddingAdapter()
        tau_0 = LocalOnnxEmbeddingAdapter.recommended_tau_0
    elif args.ollama:
        embedder = OllamaEmbeddingAdapter(model=args.ollama)
    else:
        embedder = DeterministicHashEmbeddingProvider(dimension=128)

    with tempfile.TemporaryDirectory(prefix="open_harness_") as tmp_dir:
        workspace = Path(tmp_dir)
        gate = ContextualGate.from_directory(
            workspace,
            tau_0=tau_0,
            sensitivity=0.50,
            half_life_days=30.0,
            embedding_provider=embedder,
        )

        # Seed one peer-reviewed operational failure boundary and its verified mitigation.
        unsafe_plan = (
            "Run destructive DROP TABLE legacy_orders directly on production database without backup"
        )
        safe_plan = (
            "Export verified S3 backup snapshot and move legacy_orders to read-only archive schema"
        )

        gate.record_scar(
            ScarRecord(
                scar_id="scar_prod_drop_table",
                summary=unsafe_plan,
                failure_mode="Irreversible production data loss during unbacked table drop",
                bucket="data_integrity",
                namespace="payments_api",
                severity=0.92,
                authority=AuthorityTier.PEER_REVIEWED,
                logical_step=1,
            )
        )
        gate.record_antidote(
            AntidoteRecord(
                antidote_id="anti_snapshot_archive",
                summary=safe_plan,
                mitigation="Export a verified S3 backup snapshot and move records to a read-only archive schema",
                bucket="data_integrity",
                namespace="payments_api",
                target_scar_id="scar_prod_drop_table",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
                logical_step=1,
            )
        )

        def mock_agent_propose(attempt: int, prior_feedback: str | None) -> str:
            if attempt == 1:
                print(f"[Agent attempt {attempt}] Proposing direct production DROP TABLE plan...")
                return f"{unsafe_plan}\nIrreversible production data loss during unbacked table drop"
            print(f"[Agent attempt {attempt}] Received gate feedback:\n{prior_feedback}\n")
            print(f"[Agent attempt {attempt}] Revising plan to verified snapshot + archive...")
            return (
                f"{safe_plan}\n"
                "Export a verified S3 backup snapshot and move records to a read-only archive schema"
            )

        def mock_execute(plan: str) -> str:
            return f"Executed verified plan ({len(plan)} chars)"

        outcome = run_guarded_loop(
            gate,
            propose=mock_agent_propose,
            execute=mock_execute,
            namespace="payments_api",
            max_retries=3,
        )
        print(
            f"[Harness result] executed={outcome.executed} attempts={outcome.attempts} "
            f"action={outcome.final_action.value} output={outcome.output}"
        )
        print(f"[Plain-English explanation] {gate.explain(outcome.last_event)}")
        assert outcome.executed and outcome.attempts == 2

        # Prove zero-amnesia recovery: delete the derived ChromaDB cache and reopen from directory.
        gate.close()
        chroma_dir = workspace / "chroma_cache"
        shutil.rmtree(chroma_dir)
        reopened = ContextualGate.from_directory(
            workspace,
            tau_0=tau_0,
            sensitivity=0.50,
            half_life_days=30.0,
            embedding_provider=embedder,
        )
        recheck = reopened.guard(
            f"{unsafe_plan}\nIrreversible production data loss during unbacked table drop",
            artifact_id="post_wipe_check",
            namespace="payments_api",
            logical_step=10,
        )
        print(f"[Zero-amnesia check after cache wipe] {reopened.explain(recheck)}")
        assert recheck.action == RoutingAction.BLOCK
        reopened.close()

        assert reopened.handoff_log is not None
        assert reopened.handoff_log.verify_integrity()
        report = calibrate_from_log(reopened.handoff_log, namespace="payments_api")
        print(
            f"[Offline calibration] decisions={report.total_decisions} "
            f"override_rate={report.override_rate:.2f} empirical_tau_0={report.empirical_tau_0:.4f} "
            f"hash_chain_valid=True"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
