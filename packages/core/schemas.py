"""Shared Pydantic v2 data contracts for Negative-Space Memory and Dyadic Boundary routing."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_event_id() -> str:
    return uuid4().hex


class AuthorityTier(str, Enum):
    """Ordered provenance tier governing which records may attenuate others.

    Authority separation prevents lower-trust observations (e.g. heuristic agent
    self-assessments) from overriding higher-trust boundaries (e.g. peer-reviewed
    postmortems or explicit policy invariants).
    """

    HEURISTIC = "heuristic"
    AUTOMATED_TEST = "automated_test"
    PEER_REVIEWED = "peer_reviewed"
    POLICY = "policy"

    @property
    def rank(self) -> int:
        """Return monotonic integer rank for authority dominance checks."""
        return _AUTHORITY_RANKS[self]


_AUTHORITY_RANKS: dict[AuthorityTier, int] = {
    AuthorityTier.HEURISTIC: 1,
    AuthorityTier.AUTOMATED_TEST: 2,
    AuthorityTier.PEER_REVIEWED: 3,
    AuthorityTier.POLICY: 4,
}


class RoutingAction(str, Enum):
    """Deterministic routing outcome produced by the dyadic boundary gate."""

    ALLOW = "allow"
    WARN = "warn"
    ESCALATE = "escalate"
    BLOCK = "block"


class CandidateArtifact(BaseModel):
    """A proposed code change, action plan, or tool payload evaluated by the gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    embedding: list[float] | None = None
    namespace: str = Field(default="default", min_length=1)
    bucket_hints: list[str] = Field(
        default_factory=list,
        description=(
            "Advisory bucket labels for downstream telemetry and Release 2 query "
            "pre-fetching. Never restricts or bypasses scar evaluation."
        ),
    )
    logical_step: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=_utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScarRecord(BaseModel):
    """A negative-space failure boundary representing a known defect or forbidden pattern."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scar_id: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    failure_mode: str = Field(..., min_length=1)
    bucket: str = Field(default="general", min_length=1)
    namespace: str = Field(default="default", min_length=1)
    severity: float = Field(..., ge=0.0, le=1.0)
    authority: AuthorityTier = AuthorityTier.AUTOMATED_TEST
    embedding: list[float] | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    logical_step: int = Field(default=0, ge=0)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AntidoteRecord(BaseModel):
    """A verified mitigation pattern that can attenuate matching scars when authorized."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    antidote_id: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    mitigation: str = Field(..., min_length=1)
    bucket: str = Field(default="general", min_length=1)
    namespace: str = Field(default="default", min_length=1)
    target_scar_id: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    authority: AuthorityTier = AuthorityTier.PEER_REVIEWED
    verified: bool = True
    embedding: list[float] | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    logical_step: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BucketBreakdown(BaseModel):
    """Per-bucket scoring trace emitted with every gate evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: str
    raw_pressure: float = Field(..., ge=0.0, le=1.0)
    residual_pressure: float = Field(..., ge=0.0, le=1.0)
    matched_scar_ids: list[str] = Field(default_factory=list)
    deduplicated_clusters: int = Field(default=0, ge=0)
    applied_antidote_ids: list[str] = Field(default_factory=list)
    rejected_antidote_ids: list[str] = Field(default_factory=list)


EventType = Literal[
    "scar_recorded",
    "scar_retired",
    "antidote_recorded",
    "antidote_retired",
    "gate_decision",
    "human_override",
]


class HandoffEvent(BaseModel):
    """Immutable audit record stored in the append-only JSONL handoff log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(default_factory=_new_event_id, min_length=1)
    event_type: EventType
    timestamp: datetime = Field(default_factory=_utc_now)
    namespace: str = Field(default="default", min_length=1)
    artifact_id: str | None = None
    action: RoutingAction | None = None
    overall_pressure: float | None = Field(default=None, ge=0.0, le=1.0)
    dominant_bucket: str | None = None
    max_raw_cosine: float | None = Field(default=None, ge=-1.0, le=1.0)
    bucket_breakdowns: list[BucketBreakdown] = Field(default_factory=list)
    scar: ScarRecord | None = None
    antidote: AntidoteRecord | None = None
    target_id: str | None = None
    retirement_authority: AuthorityTier | None = None
    retirement_reason: str | None = None
    original_action: RoutingAction | None = None
    override_action: RoutingAction | None = None
    override_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str | None = None
    event_hash: str | None = None
