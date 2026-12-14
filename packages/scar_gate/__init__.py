"""scar_gate v1.3: Contextual Negative-Space Gate.

Public exports: ``ContextualGate``, ``AdvancedConfig``, ``GateConfig``, ``RoutingAction``.
Lazy imports keep ``scar_gate.math_core`` and ``scar_gate.config`` usable with
zero third-party dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scar_gate.config import AdvancedConfig, GateConfig

if TYPE_CHECKING:
    from core.schemas import RoutingAction
    from scar_gate.gate import ContextualGate

__all__ = [
    "AdvancedConfig",
    "ContextualGate",
    "GateConfig",
    "RoutingAction",
]


def __getattr__(name: str) -> Any:
    if name == "ContextualGate":
        from scar_gate.gate import ContextualGate as _ContextualGate

        return _ContextualGate
    if name == "RoutingAction":
        from core.schemas import RoutingAction as _RoutingAction

        return _RoutingAction
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
