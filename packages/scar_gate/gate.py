"""ContextualGate v1.3 integrating math_core, append-only handoff_log, and derived store."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from core.embeddings import EmbeddingProvider
from core.handoff_log import HandoffLog
from core.schemas import (
    AntidoteRecord,
    AuthorityTier,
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
        max_write_authority: AuthorityTier | None = AuthorityTier.POLICY,
        allow_antidote_writes: bool = True,
        recover_partial_tail: bool = True,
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
        self._max_write_authority = max_write_authority
        self._allow_antidote_writes = allow_antidote_writes

        self._scars: dict[str, ScarRecord] = {}
        self._antidotes: dict[str, AntidoteRecord] = {}
        self._retired_scar_ids: set[str] = set()
        self._retired_antidote_ids: set[str] = set()
        if self._log is not None:
            if recover_partial_tail:
                self._log.recover_partial_tail()
            scars, antidotes = self._log.replay_state()
            self._scars.update(scars)
            self._antidotes.update(antidotes)
            for ev in self._log.iter_events():
                if ev.event_type == "scar_retired" and ev.target_id is not None:
                    if ev.target_id not in self._scars:
                        self._retired_scar_ids.add(ev.target_id)
                elif ev.event_type == "antidote_retired" and ev.target_id is not None:
                    if ev.target_id not in self._antidotes:
                        self._retired_antidote_ids.add(ev.target_id)

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        tau_0: float = 0.35,
        sensitivity: float = 0.50,
        half_life_days: float = 30.0,
        advanced: AdvancedConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        use_vector_store: bool = True,
        top_k: int = 25,
        max_write_authority: AuthorityTier | None = AuthorityTier.POLICY,
        allow_antidote_writes: bool = True,
        hmac_key: bytes | None = None,
        fsync: bool = True,
        recover_partial_tail: bool = True,
    ) -> ContextualGate:
        """Plug-and-play constructor backed by a single workspace directory.

        Stores the authoritative append-only ledger at ``<directory>/handoff.jsonl``
        and (when ``use_vector_store=True``) a disposable ChromaDB cache at
        ``<directory>/chroma_cache``. Compares the cache's recorded
        ``(event_count, head_hash)`` against ``handoff.jsonl`` on startup and
        rebuilds deterministically if the cache is missing, stale, or corrupted.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        log = HandoffLog(root / "handoff.jsonl", fsync=fsync, hmac_key=hmac_key)
        if recover_partial_tail:
            log.recover_partial_tail()

        store: DerivedVectorStore | None = None
        if use_vector_store:
            from scar_gate.store import DerivedVectorStore, _clear_chroma_cache

            cache_dir = root / "chroma_cache"
            expected_sync = log.head_state()
            scars, antidotes = log.replay_state()
            try:
                store = DerivedVectorStore.from_path(cache_dir)
                recorded_sync = store.read_sync_state()
                count_mismatch = (
                    store.scars_prior_count != len(scars)
                    or store.knowledge_live_count < len(antidotes)
                )
                needs_reindex = (recorded_sync != expected_sync) or count_mismatch
            except Exception:
                # Derived cache is corrupted or stale; wipe and rebuild deterministically.
                _clear_chroma_cache()
                if cache_dir.exists():
                    shutil.rmtree(cache_dir, ignore_errors=True)
                store = DerivedVectorStore.from_path(cache_dir)
                needs_reindex = True

            if needs_reindex:
                store.reindex_from_handoff_log(
                    log,
                    embedding_provider=embedding_provider,
                    wipe_first=True,
                )

        return cls(
            tau_0=tau_0,
            sensitivity=sensitivity,
            half_life_days=half_life_days,
            advanced=advanced,
            handoff_log=log,
            store=store,
            embedding_provider=embedding_provider,
            top_k=top_k,
            max_write_authority=max_write_authority,
            allow_antidote_writes=allow_antidote_writes,
            recover_partial_tail=False,
        )

    def as_agent_view(
        self,
        *,
        allow_heuristic_scars: bool = False,
    ) -> ContextualGate:
        """Return a restricted capability view safe to pass into an untrusted agent harness.

        An agent view can call ``evaluate()``, ``guard()``, ``format_feedback()``,
        and ``explain()``, but CANNOT record antidotes, retire scars, record human
        overrides, or declare authority above ``HEURISTIC``.
        """
        ceiling = AuthorityTier.HEURISTIC if allow_heuristic_scars else None
        return ContextualGate(
            config=self._config,
            advanced=self._advanced,
            handoff_log=self._log,
            store=self._store,
            embedding_provider=self._embedder,
            top_k=self._top_k,
            max_write_authority=ceiling,
            allow_antidote_writes=False,
            recover_partial_tail=False,
        )

    def close(self) -> None:
        """Close the attached derived vector store handle, if any."""
        if self._store is not None:
            self._store.close()

    @property
    def config(self) -> GateConfig:
        """Active 3-knob public gate configuration."""
        return self._config

    @property
    def advanced(self) -> AdvancedConfig:
        """Active locked advanced configuration."""
        return self._advanced

    @property
    def handoff_log(self) -> HandoffLog | None:
        """Attached append-only JSONL audit ledger, if configured."""
        return self._log

    @property
    def store(self) -> DerivedVectorStore | None:
        """Attached derived ChromaDB vector cache, if configured."""
        return self._store

    @property
    def max_write_authority(self) -> AuthorityTier | None:
        """Maximum authority tier this gate instance is permitted to write."""
        return self._max_write_authority

    def _sync_store_head(self) -> None:
        if self._store is not None and self._log is not None:
            count, head_hash = self._log.head_state()
            self._store.write_sync_state(count, head_hash)

    def _require_write_authority(self, required: AuthorityTier, operation: str) -> None:
        if self._max_write_authority is None:
            raise PermissionError(
                f"Read-only gate view cannot perform '{operation}' (requires {required.value})."
            )
        if required.rank > self._max_write_authority.rank:
            raise PermissionError(
                f"Writer authority ceiling '{self._max_write_authority.value}' "
                f"cannot perform '{operation}' at authority '{required.value}'."
            )

    def _resolve_embedding(self, text: str, existing: list[float] | None) -> list[float]:
        if existing is not None and len(existing) > 0:
            return existing
        if self._embedder is None:
            raise ValueError(
                "Record has no embedding and no embedding_provider was configured."
            )
        return self._embedder.embed(text)

    def record_scar(self, scar: ScarRecord) -> ScarRecord:
        """Persist a new negative-space scar to the log (source of truth) and cache.

        Enforces writer authority ceiling and immutable ``scar_id`` (re-recording
        an existing ID is rejected; use :meth:`retire_scar` for explicit retirement).
        """
        self._require_write_authority(scar.authority, f"record_scar({scar.scar_id})")
        if scar.scar_id in self._scars or scar.scar_id in self._retired_scar_ids:
            raise ValueError(
                f"Scar '{scar.scar_id}' already exists or was retired. "
                "IDs are immutable; use a new scar_id or retire_scar() explicitly."
            )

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
            self._sync_store_head()
        return hydrated

    def retire_scar(
        self,
        scar_id: str,
        *,
        authority: AuthorityTier,
        reason: str,
    ) -> HandoffEvent:
        """Explicitly retire an active scar via an authority-gated tombstone event."""
        existing = self._scars.get(scar_id)
        if existing is None:
            raise KeyError(f"Active scar '{scar_id}' not found.")
        self._require_write_authority(authority, f"retire_scar({scar_id})")
        if authority.rank < existing.authority.rank:
            raise PermissionError(
                f"Authority '{authority.value}' cannot retire scar '{scar_id}' "
                f"owned by higher authority '{existing.authority.value}'."
            )
        event = HandoffEvent(
            event_type="scar_retired",
            namespace=existing.namespace,
            target_id=scar_id,
            retirement_authority=authority,
            retirement_reason=reason,
        )
        sealed = self._log.append(event) if self._log is not None else event
        del self._scars[scar_id]
        self._retired_scar_ids.add(scar_id)
        if self._store is not None:
            self._store.delete_scar(scar_id)
            self._sync_store_head()
        return sealed

    def record_antidote(self, antidote: AntidoteRecord) -> AntidoteRecord:
        """Persist a mitigation antidote to the log (source of truth) and cache.

        Enforces ``allow_antidote_writes``, writer authority ceiling, and
        immutable ``antidote_id``.
        """
        if not self._allow_antidote_writes:
            raise PermissionError(
                f"This gate view is not permitted to record antidotes ('{antidote.antidote_id}')."
            )
        self._require_write_authority(
            antidote.authority, f"record_antidote({antidote.antidote_id})"
        )
        if (
            antidote.antidote_id in self._antidotes
            or antidote.antidote_id in self._retired_antidote_ids
        ):
            raise ValueError(
                f"Antidote '{antidote.antidote_id}' already exists or was retired. "
                "IDs are immutable; use a new antidote_id or retire_antidote() explicitly."
            )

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
            self._sync_store_head()
        return hydrated

    def retire_antidote(
        self,
        antidote_id: str,
        *,
        authority: AuthorityTier,
        reason: str,
    ) -> HandoffEvent:
        """Explicitly retire an active antidote via an authority-gated tombstone event."""
        existing = self._antidotes.get(antidote_id)
        if existing is None:
            raise KeyError(f"Active antidote '{antidote_id}' not found.")
        if not self._allow_antidote_writes:
            raise PermissionError(
                f"This gate view is not permitted to retire antidotes ('{antidote_id}')."
            )
        self._require_write_authority(authority, f"retire_antidote({antidote_id})")
        if authority.rank < existing.authority.rank:
            raise PermissionError(
                f"Authority '{authority.value}' cannot retire antidote '{antidote_id}' "
                f"owned by higher authority '{existing.authority.value}'."
            )
        event = HandoffEvent(
            event_type="antidote_retired",
            namespace=existing.namespace,
            target_id=antidote_id,
            retirement_authority=authority,
            retirement_reason=reason,
        )
        sealed = self._log.append(event) if self._log is not None else event
        del self._antidotes[antidote_id]
        self._retired_antidote_ids.add(antidote_id)
        if self._store is not None:
            self._store.delete_antidote(antidote_id)
            self._sync_store_head()
        return sealed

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
        self._require_write_authority(
            AuthorityTier.PEER_REVIEWED, f"record_override({artifact_id})"
        )
        event = HandoffEvent(
            event_type="human_override",
            namespace=namespace,
            artifact_id=artifact_id,
            original_action=original_action,
            override_action=override_action,
            override_reason=reason,
        )
        if self._log is not None:
            sealed = self._log.append(event)
            self._sync_store_head()
            return sealed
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
            sealed = self._log.append(event)
            self._sync_store_head()
            return sealed
        return event

    def guard(
        self,
        content: str,
        *,
        artifact_id: str | None = None,
        namespace: str = "default",
        logical_step: int = 0,
        embedding: list[float] | None = None,
        now: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> HandoffEvent:
        """One-call harness helper that wraps raw text into a CandidateArtifact and evaluates it."""
        candidate = CandidateArtifact(
            artifact_id=artifact_id or f"art_{uuid4().hex[:12]}",
            content=content,
            embedding=embedding,
            namespace=namespace,
            logical_step=logical_step,
            metadata=metadata or {},
        )
        return self.evaluate(candidate, now=now)

    def format_feedback(self, event: HandoffEvent) -> str:
        """Render a deterministic, structured feedback block for agent retries or human review.

        Pulls matched scar failure modes, available verified mitigations, and any
        authority-rejected antidotes directly from the gate's recorded state.
        """
        action_label = event.action.value.upper() if event.action is not None else "UNKNOWN"
        pressure = event.overall_pressure if event.overall_pressure is not None else 0.0
        bucket = event.dominant_bucket or "none"
        lines: list[str] = [
            f"[SCAR_GATE {action_label}] pressure={pressure:.3f} bucket={bucket}",
        ]

        if not event.bucket_breakdowns:
            lines.append("No active failure boundaries matched.")
            return "\n".join(lines)

        for breakdown in event.bucket_breakdowns:
            lines.append(
                f"- Bucket '{breakdown.bucket}': "
                f"residual={breakdown.residual_pressure:.3f} (raw={breakdown.raw_pressure:.3f}, "
                f"clusters={breakdown.deduplicated_clusters})"
            )
            for scar_id in breakdown.matched_scar_ids:
                scar = self._scars.get(scar_id)
                if scar is not None:
                    lines.append(
                        f"  * Scar [{scar.scar_id}] ({scar.authority.value}, severity={scar.severity:.2f}): "
                        f"{scar.summary} — Failure mode: {scar.failure_mode}"
                    )
                    # Surface any verified authorized antidote linked to this scar as guidance.
                    for anti in self._antidotes.values():
                        if (
                            anti.target_scar_id == scar.scar_id
                            and anti.verified
                            and anti.authority.rank >= scar.authority.rank
                        ):
                            lines.append(
                                f"    Verified mitigation [{anti.antidote_id}]: {anti.mitigation}"
                            )
                else:
                    lines.append(f"  * Scar [{scar_id}]")

            if breakdown.applied_antidote_ids:
                lines.append(
                    f"  * Applied mitigations: {', '.join(breakdown.applied_antidote_ids)}"
                )
            if breakdown.rejected_antidote_ids:
                lines.append(
                    "  * Authority-rejected mitigations (insufficient rank or unverified): "
                    f"{', '.join(breakdown.rejected_antidote_ids)}"
                )

        return "\n".join(lines)

    def explain(self, event: HandoffEvent) -> str:
        """Unpack a gate verdict into plain English for developers and reviewers.

        Translates numerical pressures, threshold margins, cluster deduplication,
        and authority rejections into a concise, readable narrative with zero LLM calls.
        """
        action = event.action
        pressure = event.overall_pressure if event.overall_pressure is not None else 0.0
        tau_0 = float(event.metadata.get("tau_0", self._config.tau_0))
        t_block = float(
            event.metadata.get(
                "block_threshold", self._config.block_threshold(self._advanced)
            )
        )
        t_warn = float(
            event.metadata.get(
                "warn_threshold", self._config.warn_threshold(self._advanced)
            )
        )

        if not event.bucket_breakdowns:
            return (
                f"Allowed: no past failure boundaries matched above the similarity "
                f"noise floor (tau_0={tau_0:.2f})."
            )

        dominant = event.bucket_breakdowns[0]
        primary_scar_id = dominant.matched_scar_ids[0] if dominant.matched_scar_ids else None
        primary_scar = self._scars.get(primary_scar_id) if primary_scar_id else None

        if primary_scar is not None:
            scar_desc = (
                f"'{primary_scar.scar_id}' ({primary_scar.authority.value}, "
                f"severity {primary_scar.severity:.2f}: \"{primary_scar.summary}\")"
            )
        elif primary_scar_id is not None:
            scar_desc = f"'{primary_scar_id}'"
        else:
            scar_desc = "a recorded boundary"

        parts: list[str] = []
        if action == RoutingAction.BLOCK:
            parts.append(
                f"Blocked in '{dominant.bucket}' (pressure {pressure:.2f} >= "
                f"block threshold {t_block:.2f}): matches past failure {scar_desc}."
            )
        elif action == RoutingAction.ESCALATE:
            parts.append(
                f"Escalated for human review in '{dominant.bucket}' (pressure {pressure:.2f} "
                f"sits inside the {self._advanced.tie_breaker_margin:.2f} conservative margin "
                f"below block threshold {t_block:.2f}): resembles past failure {scar_desc}."
            )
        elif action == RoutingAction.WARN:
            parts.append(
                f"Allowed with warning in '{dominant.bucket}' (pressure {pressure:.2f} >= "
                f"warn threshold {t_warn:.2f}): resembles past failure {scar_desc}."
            )
        elif action == RoutingAction.ALLOW and dominant.applied_antidote_ids:
            applied = ", ".join(f"'{aid}'" for aid in dominant.applied_antidote_ids)
            parts.append(
                f"Allowed (mitigated) in '{dominant.bucket}': matched {scar_desc} "
                f"(raw pressure {dominant.raw_pressure:.2f} -> residual {pressure:.2f} "
                f"after verified mitigation {applied})."
            )
        else:
            parts.append(
                f"Allowed: matched {scar_desc} in '{dominant.bucket}', but residual "
                f"pressure ({pressure:.2f}) is below the warning threshold ({t_warn:.2f}) "
                "due to age decay or weak overlap."
            )

        if len(dominant.matched_scar_ids) > dominant.deduplicated_clusters:
            parts.append(
                f"Deduplicated {len(dominant.matched_scar_ids)} near-identical scars into "
                f"{dominant.deduplicated_clusters} cluster(s) to prevent duplicate-log inflation."
            )

        if dominant.rejected_antidote_ids:
            rejected = ", ".join(f"'{aid}'" for aid in dominant.rejected_antidote_ids)
            parts.append(
                f"Ignored {len(dominant.rejected_antidote_ids)} unauthorized mitigation(s) "
                f"({rejected}) due to insufficient authority rank or missing verification."
            )

        if action in (RoutingAction.BLOCK, RoutingAction.ESCALATE) and primary_scar is not None:
            for anti in self._antidotes.values():
                if (
                    anti.target_scar_id == primary_scar.scar_id
                    and anti.verified
                    and anti.authority.rank >= primary_scar.authority.rank
                ):
                    parts.append(f"Recommended verified fix: {anti.mitigation}.")
                    break

        return " ".join(parts)


