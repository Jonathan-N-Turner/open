"""ContextualGate v1.3 integrating math_core, append-only handoff_log, and derived store."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from core.embeddings import EmbeddingProvider
from core.handoff_log import HandoffLog
from core.schemas import (
    AntidoteRecord,
    BucketBreakdown,
    CandidateArtifact,
    HandoffEvent,
    RoutingAction,
    ScarRecord,
)
from scar_gate.config import DEFAULT_ADVANCED_CONFIG, AdvancedConfig, GateConfig
from scar_gate.math_core import (
    AntidoteInput,
    ScarInput,
    cosine_similarity,
    score_buckets,
)

if TYPE_CHECKING:
    from scar_gate.store import DerivedVectorStore


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _elapsed_days(reference: datetime, created: datetime) -> float:
    delta = _ensure_utc(reference) - _ensure_utc(created)
    return max(0.0, delta.total_seconds() / 86400.0)


class ContextualGate:
    """Dyadic Boundary Gate (v1.3) for Negative-Space Memory routing.

    Exposes 3 public knobs (``tau_0``, ``sensitivity``, ``half_life_days``) plus
    an optional locked :class:`AdvancedConfig`. Persists every recorded scar,
    antidote, routing decision, and human override to an append-only
    :class:`HandoffLog` when provided.
    """

    def __init__(
        self,
        *,
        tau_0: float = 0.35,
        sensitivity: float = 0.50,
        half_life_days: float = 30.0,
        config: GateConfig | None = None,
        advanced: AdvancedConfig | None = None,
        handoff_log: HandoffLog | None = None,
        store: DerivedVectorStore | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        top_k: int = 25,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be > 0")
        self._config = (
            config
            if config is not None
            else GateConfig(
                tau_0=tau_0,
                sensitivity=sensitivity,
                half_life_days=half_life_days,
            )
        )
        self._advanced = advanced if advanced is not None else DEFAULT_ADVANCED_CONFIG
        self._log = handoff_log
        self._store = store
        self._embedder = embedding_provider
        self._top_k = top_k

        self._scars: dict[str, ScarRecord] = {}
        self._antidotes: dict[str, AntidoteRecord] = {}
        if self._log is not None:
            scars, antidotes = self._log.replay_state()
            self._scars.update(scars)
            self._antidotes.update(antidotes)

    @property
    def config(self) -> GateConfig:
        """Active 3-knob public gate configuration."""
        return self._config

    @property
    def advanced(self) -> AdvancedConfig:
        """Active locked advanced configuration."""
        return self._advanced

    def _resolve_embedding(self, text: str, existing: list[float] | None) -> list[float]:
        if existing is not None and len(existing) > 0:
            return existing
        if self._embedder is None:
            raise ValueError(
                "Record has no embedding and no embedding_provider was configured."
            )
        return self._embedder.embed(text)

    def record_scar(self, scar: ScarRecord) -> ScarRecord:
        """Persist a new negative-space scar to the log (source of truth) and cache."""
        vec = self._resolve_embedding(f"{scar.summary}\n{scar.failure_mode}", scar.embedding)
        hydrated = scar.model_copy(update={"embedding": vec}) if scar.embedding is None else scar

        if self._log is not None:
            self._log.append(
                HandoffEvent(
                    event_type="scar_recorded",
                    namespace=hydrated.namespace,
                    scar=hydrated,
                )
            )
        self._scars[hydrated.scar_id] = hydrated
        if self._store is not None:
            self._store.upsert_scar(hydrated)
        return hydrated

    def record_antidote(self, antidote: AntidoteRecord) -> AntidoteRecord:
        """Persist a mitigation antidote to the log (source of truth) and cache."""
        vec = self._resolve_embedding(
            f"{antidote.summary}\n{antidote.mitigation}", antidote.embedding
        )
        hydrated = (
            antidote.model_copy(update={"embedding": vec})
            if antidote.embedding is None
            else antidote
        )

        if self._log is not None:
            self._log.append(
                HandoffEvent(
                    event_type="antidote_recorded",
                    namespace=hydrated.namespace,
                    antidote=hydrated,
                )
            )
        self._antidotes[hydrated.antidote_id] = hydrated
        if self._store is not None:
            self._store.upsert_antidote(hydrated)
        return hydrated

    def record_override(
        self,
        artifact_id: str,
        override_action: RoutingAction,
        *,
        reason: str,
        namespace: str = "default",
        original_action: RoutingAction | None = None,
    ) -> HandoffEvent:
        """Record an explicit human override for offline calibration telemetry."""
        event = HandoffEvent(
            event_type="human_override",
            namespace=namespace,
            artifact_id=artifact_id,
            original_action=original_action,
            override_action=override_action,
            override_reason=reason,
        )
        if self._log is not None:
            return self._log.append(event)
        return event

    def evaluate(
        self,
        candidate: CandidateArtifact,
        *,
        scars: Sequence[ScarRecord] | None = None,
        antidotes: Sequence[AntidoteRecord] | None = None,
        now: datetime | None = None,
    ) -> HandoffEvent:
        """Evaluate a candidate artifact against negative-space boundaries and mitigations."""
        cand_vec = self._resolve_embedding(candidate.content, candidate.embedding)
        eval_time = now if now is not None else candidate.created_at

        scar_pairs: list[tuple[ScarRecord, float]] = []
        antidote_pairs: list[tuple[AntidoteRecord, float]] = []

        if scars is not None:
            for s in scars:
                if s.namespace != candidate.namespace:
                    continue
                s_vec = self._resolve_embedding(f"{s.summary}\n{s.failure_mode}", s.embedding)
                scar_pairs.append((s, cosine_similarity(cand_vec, s_vec)))
        elif self._store is not None:
            scar_pairs = self._store.query_scars(
                cand_vec,
                namespace=candidate.namespace,
                top_k=self._top_k,
            )
        else:
            for s in self._scars.values():
                if s.namespace != candidate.namespace:
                    continue
                s_vec = self._resolve_embedding(f"{s.summary}\n{s.failure_mode}", s.embedding)
                scar_pairs.append((s, cosine_similarity(cand_vec, s_vec)))

        if antidotes is not None:
            for a in antidotes:
                if a.namespace != candidate.namespace:
                    continue
                a_vec = self._resolve_embedding(f"{a.summary}\n{a.mitigation}", a.embedding)
                antidote_pairs.append((a, cosine_similarity(cand_vec, a_vec)))
        elif self._store is not None:
            antidote_pairs = self._store.query_antidotes(
                cand_vec,
                namespace=candidate.namespace,
                top_k=self._top_k,
            )
        else:
            for a in self._antidotes.values():
                if a.namespace != candidate.namespace:
                    continue
                a_vec = self._resolve_embedding(f"{a.summary}\n{a.mitigation}", a.embedding)
                antidote_pairs.append((a, cosine_similarity(cand_vec, a_vec)))

        scar_inputs = [
            ScarInput(
                scar_id=s.scar_id,
                bucket=s.bucket,
                raw_cosine=sim,
                severity=s.severity,
                authority=s.authority.value,
                elapsed_days=_elapsed_days(eval_time, s.created_at),
                elapsed_steps=max(0, candidate.logical_step - s.logical_step),
                embedding=s.embedding,
                cluster_key=s.failure_mode,
            )
            for s, sim in scar_pairs
        ]

        antidote_inputs = [
            AntidoteInput(
                antidote_id=a.antidote_id,
                bucket=a.bucket,
                raw_cosine=sim,
                confidence=a.confidence,
                authority=a.authority.value,
                verified=a.verified,
                target_scar_id=a.target_scar_id,
                elapsed_days=_elapsed_days(eval_time, a.created_at),
                elapsed_steps=max(0, candidate.logical_step - a.logical_step),
            )
            for a, sim in antidote_pairs
        ]

        evaluation = score_buckets(
            scar_inputs,
            antidote_inputs,
            config=self._config,
            advanced=self._advanced,
        )

        breakdowns = [
            BucketBreakdown(
                bucket=b.bucket,
                raw_pressure=round(b.raw_pressure, 6),
                residual_pressure=round(b.residual_pressure, 6),
                matched_scar_ids=list(b.matched_scar_ids),
                deduplicated_clusters=b.deduplicated_clusters,
                applied_antidote_ids=list(b.applied_antidote_ids),
                rejected_antidote_ids=list(b.rejected_antidote_ids),
            )
            for b in evaluation.buckets
        ]

        event = HandoffEvent(
            event_type="gate_decision",
            timestamp=_ensure_utc(eval_time),
            namespace=candidate.namespace,
            artifact_id=candidate.artifact_id,
            action=RoutingAction(evaluation.action),
            overall_pressure=round(evaluation.overall_pressure, 6),
            dominant_bucket=evaluation.dominant_bucket,
            max_raw_cosine=round(evaluation.max_raw_cosine, 6),
            bucket_breakdowns=breakdowns,
            metadata={
                "block_threshold": round(evaluation.block_threshold, 6),
                "warn_threshold": round(evaluation.warn_threshold, 6),
                "tau_0": self._config.tau_0,
                "sensitivity": self._config.sensitivity,
            },
        )
        if self._log is not None:
            return self._log.append(event)
        return event
