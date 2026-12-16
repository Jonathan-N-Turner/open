"""Pure-stdlib deterministic math core for scar_gate v1.3.

Implements:
- ``sharpened_sim``: Baseline noise-floor subtraction and power sharpening.
- ``dual_clock_decay``: Combined wall-clock and logical-step exponential decay.
- ``deduplicate_scars``: Order-invariant clustering with bounded corroboration.
- ``score_buckets``: Authority-separated antidote attenuation, Noisy-OR bucket
  aggregation, deterministic tie-breaking, and conservative boundary routing.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from scar_gate.config import DEFAULT_ADVANCED_CONFIG, AdvancedConfig, GateConfig

RoutingLiteral = Literal["allow", "warn", "escalate", "block"]

AUTHORITY_RANKS: dict[str, int] = {
    "heuristic": 1,
    "automated_test": 2,
    "peer_reviewed": 3,
    "policy": 4,
}


def authority_rank(tier: str) -> int:
    """Return integer rank for an authority tier string."""
    normalized = tier.lower().strip()
    if normalized not in AUTHORITY_RANKS:
        raise ValueError(
            f"Unknown authority tier '{tier}'. Expected one of {sorted(AUTHORITY_RANKS)}."
        )
    return AUTHORITY_RANKS[normalized]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute exact cosine similarity between two equal-length vectors.

    Returns ``0.0`` if either vector has zero Euclidean norm.
    """
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    if len(a) == 0:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        norm_a += fx * fx
        norm_b += fy * fy
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = dot / math.sqrt(norm_a * norm_b)
    return max(-1.0, min(1.0, sim))


def sharpened_sim(raw_cosine: float, tau_0: float, gamma: float = 2.0) -> float:
    """Remove embedding anisotropy floor ``tau_0`` and sharpen signal with ``gamma``.

    Formula:
        ``0.0`` if ``raw_cosine <= tau_0``
        ``((clamp(raw_cosine, -1, 1) - tau_0) / (1.0 - tau_0)) ** gamma`` otherwise.
    """
    if not 0.0 <= tau_0 < 1.0:
        raise ValueError(f"tau_0 must be in [0.0, 1.0), got {tau_0}")
    if gamma < 1.0:
        raise ValueError(f"gamma must be >= 1.0, got {gamma}")

    clamped = max(-1.0, min(1.0, float(raw_cosine)))
    if clamped <= tau_0:
        return 0.0
    normalized = (clamped - tau_0) / (1.0 - tau_0)
    normalized = max(0.0, min(1.0, normalized))
    return float(normalized**gamma)


def dual_clock_decay(
    elapsed_days: float,
    elapsed_steps: int,
    half_life_days: float,
    logical_half_life_steps: float,
    *,
    wall_weight: float = 0.5,
    is_critical: bool = False,
    critical_floor: float = 0.82,
) -> float:
    """Compute dual-clock exponential decay combining calendar time and logical steps.

    For non-critical scars:
        ``d = 2 ** (-(wall_weight * (dt / T_half) + (1 - wall_weight) * (dn / L_half)))``

    For critical scars (``is_critical=True``), smoothly approaches ``critical_floor``
    from above so recency ordering is preserved while never dropping below the floor:
        ``d_critical = critical_floor + (1.0 - critical_floor) * d``
    """
    if half_life_days <= 0.0:
        raise ValueError("half_life_days must be > 0.0")
    if logical_half_life_steps <= 0.0:
        raise ValueError("logical_half_life_steps must be > 0.0")
    if not 0.0 <= wall_weight <= 1.0:
        raise ValueError("wall_weight must be in [0.0, 1.0]")
    if not 0.0 <= critical_floor <= 1.0:
        raise ValueError("critical_floor must be in [0.0, 1.0]")

    dt = max(0.0, float(elapsed_days))
    dn = max(0, int(elapsed_steps))
    exponent = wall_weight * (dt / half_life_days) + (1.0 - wall_weight) * (
        dn / logical_half_life_steps
    )
    base_decay = float(2.0 ** (-exponent))
    if is_critical:
        return float(critical_floor + (1.0 - critical_floor) * base_decay)
    return base_decay


@dataclass(frozen=True)
class ScarInput:
    """Lightweight stdlib input representing one scar evaluated against a candidate."""

    scar_id: str
    bucket: str
    raw_cosine: float
    severity: float
    authority: str = "automated_test"
    elapsed_days: float = 0.0
    elapsed_steps: int = 0
    embedding: Sequence[float] | None = None
    cluster_key: str | None = None


@dataclass(frozen=True)
class AntidoteInput:
    """Lightweight stdlib input representing one mitigation evaluated against a candidate."""

    antidote_id: str
    bucket: str
    raw_cosine: float
    confidence: float = 1.0
    authority: str = "peer_reviewed"
    verified: bool = True
    target_scar_id: str | None = None
    elapsed_days: float = 0.0
    elapsed_steps: int = 0


@dataclass(frozen=True)
class ScoredScar:
    """Intermediate per-scar state after sharpening and dual-clock decay."""

    scar_id: str
    bucket: str
    raw_cosine: float
    sharpened_similarity: float
    decay_factor: float
    severity: float
    pressure: float
    authority: str
    authority_rank: int
    is_critical: bool
    embedding: Sequence[float] | None = None
    cluster_key: str | None = None


@dataclass(frozen=True)
class DeduplicatedScar:
    """A deduplicated scar cluster with bounded corroboration pressure."""

    leader_id: str
    bucket: str
    member_ids: tuple[str, ...]
    duplicate_count: int
    base_pressure: float
    corroboration_multiplier: float
    pressure: float
    authority: str
    authority_rank: int
    is_critical: bool


def deduplicate_scars(
    scars: Sequence[ScoredScar],
    *,
    sim_threshold: float = 0.92,
    corroboration_cap: float = 1.25,
) -> list[DeduplicatedScar]:
    """Deterministically cluster near-duplicate scars within the same bucket.

    Prevents scar-flooding attacks where repeated logs of the same minor issue
    artificially inflate bucket pressure. Input order does not affect output.
    """
    if not 0.0 < sim_threshold <= 1.0:
        raise ValueError("sim_threshold must be in (0.0, 1.0]")
    if corroboration_cap < 1.0:
        raise ValueError("corroboration_cap must be >= 1.0")
    if not scars:
        return []

    ordered = sorted(
        scars,
        key=lambda s: (-s.pressure, -s.authority_rank, -s.severity, s.scar_id),
    )

    clusters: list[list[ScoredScar]] = []
    for item in ordered:
        best_idx: int | None = None
        best_sim = -1.0
        for idx, members in enumerate(clusters):
            leader = members[0]
            if leader.bucket != item.bucket:
                continue
            matched = False
            pair_sim = 0.0
            if leader.embedding is not None and item.embedding is not None:
                if len(leader.embedding) == len(item.embedding):
                    pair_sim = cosine_similarity(leader.embedding, item.embedding)
                    matched = pair_sim >= sim_threshold
            elif (
                leader.cluster_key is not None
                and item.cluster_key is not None
                and leader.cluster_key == item.cluster_key
            ):
                pair_sim = 1.0
                matched = True

            if matched and (
                pair_sim > best_sim
                or (
                    math.isclose(pair_sim, best_sim, abs_tol=1e-12)
                    and best_idx is not None
                    and leader.scar_id < clusters[best_idx][0].scar_id
                )
            ):
                best_sim = pair_sim
                best_idx = idx

        if best_idx is None:
            clusters.append([item])
        else:
            clusters[best_idx].append(item)

    result: list[DeduplicatedScar] = []
    for members in clusters:
        leader = members[0]
        count = len(members)
        # Saturating logarithmic corroboration boost strictly capped at corroboration_cap.
        multiplier = min(corroboration_cap, 1.0 + 0.10 * math.log(count))
        boosted = min(1.0, leader.pressure * multiplier)
        member_ids = tuple(sorted(m.scar_id for m in members))
        max_rank = max(m.authority_rank for m in members)
        # Preserve highest authority tier present in cluster.
        highest_auth = max(members, key=lambda m: (m.authority_rank, m.scar_id)).authority
        any_critical = any(m.is_critical for m in members)
        result.append(
            DeduplicatedScar(
                leader_id=leader.scar_id,
                bucket=leader.bucket,
                member_ids=member_ids,
                duplicate_count=count,
                base_pressure=leader.pressure,
                corroboration_multiplier=multiplier,
                pressure=boosted,
                authority=highest_auth,
                authority_rank=max_rank,
                is_critical=any_critical,
            )
        )

    result.sort(key=lambda c: (-c.pressure, -c.authority_rank, c.leader_id))
    return result


@dataclass(frozen=True)
class BucketScore:
    """Aggregated scoring breakdown for a single orthogonal risk bucket."""

    bucket: str
    raw_pressure: float
    residual_pressure: float
    max_authority_rank: int
    matched_scar_ids: tuple[str, ...]
    deduplicated_clusters: int
    applied_antidote_ids: tuple[str, ...] = field(default_factory=tuple)
    rejected_antidote_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GateEvaluation:
    """Complete deterministic output of :func:`score_buckets`."""

    action: RoutingLiteral
    overall_pressure: float
    dominant_bucket: str | None
    max_raw_cosine: float
    block_threshold: float
    warn_threshold: float
    buckets: tuple[BucketScore, ...]


def _noisy_or(pressures: Sequence[float]) -> float:
    survival = 1.0
    for p in pressures:
        clamped = max(0.0, min(1.0, float(p)))
        survival *= 1.0 - clamped
    return max(0.0, min(1.0, 1.0 - survival))


def score_buckets(
    scars: Sequence[ScarInput],
    antidotes: Sequence[AntidoteInput],
    config: GateConfig,
    advanced: AdvancedConfig | None = None,
) -> GateEvaluation:
    """Score scars and antidotes across isolated buckets and choose a routing action.

    Guarantees:
    - Noise floor suppression via :func:`sharpened_sim`.
    - Dual-clock aging with critical-scar floor protection.
    - Deduplication against scar-flooding attacks.
    - Strict bucket isolation (antidotes never cross-attenuate unrelated buckets).
    - Authority separation (lower-rank or unverified antidotes cannot weaken scars).
    - Conservative tie-breaking on boundary ambiguity.
    """
    adv = advanced if advanced is not None else DEFAULT_ADVANCED_CONFIG
    t_block = config.block_threshold(adv)
    t_warn = config.warn_threshold(adv)

    max_raw_cosine = max((max(-1.0, min(1.0, float(s.raw_cosine))) for s in scars), default=0.0)

    by_bucket: dict[str, list[ScoredScar]] = defaultdict(list)
    for scar in scars:
        if not 0.0 <= scar.severity <= 1.0:
            raise ValueError(f"Scar '{scar.scar_id}' severity must be in [0.0, 1.0]")
        rank = authority_rank(scar.authority)
        sim = sharpened_sim(scar.raw_cosine, config.tau_0, adv.sharpen_gamma)
        if sim <= 0.0:
            continue
        is_critical = scar.severity >= adv.critical_severity_floor
        decay = dual_clock_decay(
            scar.elapsed_days,
            scar.elapsed_steps,
            config.half_life_days,
            adv.logical_half_life_steps,
            wall_weight=adv.wall_clock_weight,
            is_critical=is_critical,
            critical_floor=adv.critical_decay_floor,
        )
        pressure = max(0.0, min(1.0, sim * scar.severity * decay))
        by_bucket[scar.bucket].append(
            ScoredScar(
                scar_id=scar.scar_id,
                bucket=scar.bucket,
                raw_cosine=max(-1.0, min(1.0, float(scar.raw_cosine))),
                sharpened_similarity=sim,
                decay_factor=decay,
                severity=scar.severity,
                pressure=pressure,
                authority=scar.authority.lower().strip(),
                authority_rank=rank,
                is_critical=is_critical,
                embedding=scar.embedding,
                cluster_key=scar.cluster_key,
            )
        )

    bucket_scores: list[BucketScore] = []
    for bucket_name in sorted(by_bucket):
        clusters = deduplicate_scars(
            by_bucket[bucket_name],
            sim_threshold=adv.dedup_sim_threshold,
            corroboration_cap=adv.dedup_corroboration_cap,
        )
        raw_pressures: list[float] = []
        residual_pressures: list[float] = []
        matched_ids_ordered: list[str] = []
        seen_matched_ids: set[str] = set()
        applied_ids: set[str] = set()
        rejected_ids: set[str] = set()
        max_rank = 0

        for cluster in clusters:
            raw_pressures.append(cluster.pressure)
            for mid in (cluster.leader_id, *cluster.member_ids):
                if mid not in seen_matched_ids:
                    seen_matched_ids.add(mid)
                    matched_ids_ordered.append(mid)
            max_rank = max(max_rank, cluster.authority_rank)

            best_attenuation = 0.0
            best_antidote_id: str | None = None

            for anti in antidotes:
                if not 0.0 <= anti.confidence <= 1.0:
                    raise ValueError(
                        f"Antidote '{anti.antidote_id}' confidence must be in [0.0, 1.0]"
                    )
                anti_rank = authority_rank(anti.authority)
                explicitly_linked = (
                    anti.target_scar_id is not None and anti.target_scar_id in cluster.member_ids
                )
                same_bucket_generic = (
                    anti.target_scar_id is None and anti.bucket == cluster.bucket
                )
                if not (explicitly_linked or same_bucket_generic):
                    continue

                anti_sim = sharpened_sim(anti.raw_cosine, config.tau_0, adv.sharpen_gamma)
                if anti_sim <= 0.0:
                    continue

                # Authority separation check: lower-authority or unverified antidotes are rejected.
                if not anti.verified or anti_rank < cluster.authority_rank:
                    rejected_ids.add(anti.antidote_id)
                    continue

                anti_decay = dual_clock_decay(
                    anti.elapsed_days,
                    anti.elapsed_steps,
                    config.half_life_days,
                    adv.logical_half_life_steps,
                    wall_weight=adv.wall_clock_weight,
                    is_critical=False,
                )
                strength = anti_sim * anti.confidence * anti_decay

                # Critical policy scars cannot be fully cleared by unlinked generic advice.
                if cluster.is_critical and cluster.authority == "policy" and not explicitly_linked:
                    cap = adv.unlinked_policy_attenuation_cap
                else:
                    cap = adv.antidote_max_attenuation

                attenuation = max(0.0, min(cap, strength))
                if attenuation > best_attenuation or (
                    math.isclose(attenuation, best_attenuation, abs_tol=1e-12)
                    and attenuation > 0.0
                    and (best_antidote_id is None or anti.antidote_id < best_antidote_id)
                ):
                    best_attenuation = attenuation
                    best_antidote_id = anti.antidote_id

            if best_antidote_id is not None and best_attenuation > 0.0:
                applied_ids.add(best_antidote_id)

            residual_pressures.append(cluster.pressure * (1.0 - best_attenuation))

        bucket_scores.append(
            BucketScore(
                bucket=bucket_name,
                raw_pressure=_noisy_or(raw_pressures),
                residual_pressure=_noisy_or(residual_pressures),
                max_authority_rank=max_rank,
                matched_scar_ids=tuple(matched_ids_ordered),
                deduplicated_clusters=len(clusters),
                applied_antidote_ids=tuple(sorted(applied_ids)),
                rejected_antidote_ids=tuple(sorted(rejected_ids)),
            )
        )

    # Deterministic tie-breaking: highest residual pressure, highest authority rank, then bucket name.
    bucket_scores.sort(key=lambda b: (-b.residual_pressure, -b.max_authority_rank, b.bucket))

    if not bucket_scores:
        return GateEvaluation(
            action="allow",
            overall_pressure=0.0,
            dominant_bucket=None,
            max_raw_cosine=max_raw_cosine,
            block_threshold=t_block,
            warn_threshold=t_warn,
            buckets=(),
        )

    dominant = bucket_scores[0]
    overall = dominant.residual_pressure
    eps = 1e-9
    margin = adv.tie_breaker_margin

    action: RoutingLiteral
    if overall >= t_block - eps:
        action = "block"
    elif overall >= (t_block - margin) - eps:
        # Conservative tie-breaker on blocking boundary ambiguity.
        action = "escalate"
    elif overall >= t_warn - eps:
        action = "warn"
    elif (
        overall >= (t_warn - margin) - eps
        and dominant.max_authority_rank >= AUTHORITY_RANKS["peer_reviewed"]
        and not dominant.applied_antidote_ids
    ):
        # Conservative tie-breaker near warning boundary for unmitigated high-authority scars.
        action = "warn"
    else:
        action = "allow"

    return GateEvaluation(
        action=action,
        overall_pressure=overall,
        dominant_bucket=dominant.bucket,
        max_raw_cosine=max_raw_cosine,
        block_threshold=t_block,
        warn_threshold=t_warn,
        buckets=tuple(bucket_scores),
    )
