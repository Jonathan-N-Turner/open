"""Shared schemas, append-only audit log, embedding protocols, and offline calibration."""

from core.calibrator import CalibrationReport, calibrate_cosine_distribution, calibrate_from_log
from core.embeddings import (
    DeterministicHashEmbeddingProvider,
    EmbeddingError,
    EmbeddingProvider,
    LocalOnnxEmbeddingAdapter,
    OllamaEmbeddingAdapter,
)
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

__all__ = [
    "AntidoteRecord",
    "AuthorityTier",
    "BucketBreakdown",
    "CalibrationReport",
    "CandidateArtifact",
    "DeterministicHashEmbeddingProvider",
    "EmbeddingError",
    "EmbeddingProvider",
    "HandoffEvent",
    "HandoffLog",
    "LocalOnnxEmbeddingAdapter",
    "OllamaEmbeddingAdapter",
    "RoutingAction",
    "ScarRecord",
    "calibrate_cosine_distribution",
    "calibrate_from_log",
]
