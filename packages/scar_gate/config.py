"""Configuration dataclasses for scar_gate v1.3 (3-knob public API + locked AdvancedConfig).

Pure Python standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AdvancedConfig:
    """Locked internal invariants for scar_gate v1.3.

    Most deployments should tune only the 3 public knobs in :class:`GateConfig`.
    Override fields here only when validating custom calibration experiments.
    """

    sharpen_gamma: float = 2.0
    logical_half_life_steps: float = 200.0
    wall_clock_weight: float = 0.5
    dedup_sim_threshold: float = 0.92
    dedup_corroboration_cap: float = 1.25
    antidote_max_attenuation: float = 0.90
    unlinked_policy_attenuation_cap: float = 0.35
    tie_breaker_margin: float = 0.05
    critical_severity_floor: float = 0.90
    critical_decay_floor: float = 0.82
    warn_ratio: float = 0.55
    min_block_threshold: float = 0.40
    max_block_threshold: float = 0.88

    def __post_init__(self) -> None:
        if self.sharpen_gamma < 1.0:
            raise ValueError("sharpen_gamma must be >= 1.0")
        if self.logical_half_life_steps <= 0.0:
            raise ValueError("logical_half_life_steps must be > 0.0")
        if not 0.0 <= self.wall_clock_weight <= 1.0:
            raise ValueError("wall_clock_weight must be in [0.0, 1.0]")
        if not 0.0 < self.dedup_sim_threshold <= 1.0:
            raise ValueError("dedup_sim_threshold must be in (0.0, 1.0]")
        if self.dedup_corroboration_cap < 1.0:
            raise ValueError("dedup_corroboration_cap must be >= 1.0")
        if not 0.0 <= self.antidote_max_attenuation <= 1.0:
            raise ValueError("antidote_max_attenuation must be in [0.0, 1.0]")
        if not 0.0 <= self.unlinked_policy_attenuation_cap <= self.antidote_max_attenuation:
            raise ValueError(
                "unlinked_policy_attenuation_cap must be in [0.0, antidote_max_attenuation]"
            )
        if not 0.0 <= self.tie_breaker_margin < 0.5:
            raise ValueError("tie_breaker_margin must be in [0.0, 0.5)")
        if not 0.0 < self.critical_severity_floor <= 1.0:
            raise ValueError("critical_severity_floor must be in (0.0, 1.0]")
        if not 0.0 <= self.critical_decay_floor <= 1.0:
            raise ValueError("critical_decay_floor must be in [0.0, 1.0]")
        if not 0.0 < self.warn_ratio < 1.0:
            raise ValueError("warn_ratio must be in (0.0, 1.0)")
        if not 0.0 < self.min_block_threshold < self.max_block_threshold <= 1.0:
            raise ValueError(
                "Must satisfy 0.0 < min_block_threshold < max_block_threshold <= 1.0"
            )


DEFAULT_ADVANCED_CONFIG = AdvancedConfig()


@dataclass(frozen=True)
class GateConfig:
    """Three-knob public configuration for :class:`ContextualGate`.

    Attributes:
        tau_0: Empirical baseline cosine noise floor in ``[0.0, 0.95)``.
            Similarities at or below ``tau_0`` map to zero sharpened similarity.
        sensitivity: Risk strictness knob in ``(0.0, 1.0]``. Higher values lower
            the blocking and warning thresholds.
        half_life_days: Calendar wall-clock half-life (in days) for dual-clock
            decay of non-critical scars.
    """

    tau_0: float = 0.35
    sensitivity: float = 0.50
    half_life_days: float = 30.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.tau_0 < 0.95:
            raise ValueError("tau_0 must be in [0.0, 0.95)")
        if not 0.0 < self.sensitivity <= 1.0:
            raise ValueError("sensitivity must be in (0.0, 1.0]")
        if self.half_life_days <= 0.0:
            raise ValueError("half_life_days must be > 0.0")

    def block_threshold(self, advanced: AdvancedConfig = DEFAULT_ADVANCED_CONFIG) -> float:
        """Compute the blocking pressure threshold from ``sensitivity``."""
        raw = 1.0 - 0.55 * self.sensitivity
        return max(advanced.min_block_threshold, min(advanced.max_block_threshold, raw))

    def warn_threshold(self, advanced: AdvancedConfig = DEFAULT_ADVANCED_CONFIG) -> float:
        """Compute the warning pressure threshold from ``sensitivity``."""
        t_block = self.block_threshold(advanced)
        raw = t_block * advanced.warn_ratio
        return max(0.10, min(t_block - advanced.tie_breaker_margin - 0.05, raw))
