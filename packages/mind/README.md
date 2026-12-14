# `packages/mind` — Roadmap Stub (DIE v0.1)

> **Status:** Roadmap documentation only. Release 1 ships `packages/core` and `packages/scar_gate` (v1.3) with zero unfinished code in `packages/mind`.

## Scope: Dyadic Index Engine (DIE v0.1)

`packages/mind` will layer structured memory lifecycle management and proactive retrieval on top of the immutable `HandoffLog` (`packages/core`) and deterministic boundary routing (`packages/scar_gate`).

### 1. Three-Tier Structured Upserts (`T0` / `T1` / `T2`)

Every memory write is classified into one of three explicit durability and authority tiers before touching a derived index:

| Tier | Name | Scope & Lifetime | Allowed Authority | Persistence |
| :--- | :--- | :--- | :--- | :--- |
| **T0** | Ephemeral Working Context | Single turn / active diff / tool call output | None (unranked scratch state) | In-memory only; never written to `HandoffLog` |
| **T1** | Session / Branch Candidate Store | Active task, PR branch, or CI run | `heuristic`, `automated_test` | Appended to branch-scoped log; decays normally under dual-clock aging |
| **T2** | Verified Boundary & Antidote Store | Repository or organization durable memory | `peer_reviewed`, `policy` | Appended to canonical `HandoffLog`; projected to `scars_prior` and `knowledge_live` |

**Promotion Invariant:** Records never jump from `T0` to `T2` automatically. Promotion requires explicit verification evidence (deterministic test pass for `T1`, human review or policy sign-off for `T2`), preserving authority separation end-to-end.

### 2. Anticipatory Query Pump

Instead of waiting until a candidate artifact is fully generated to discover a blocking scar, DIE v0.1 will introduce a bounded **Anticipatory Query Pump**:

- **Trigger signals:** File-path changes, symbol-graph edits, dependency updates, or task-intent shifts emit lightweight namespace-scoped pre-fetch queries against `scars_prior` and `knowledge_live`.
- **Latency & noise budget:** Pre-fetched boundaries pass through the exact same `sharpened_sim` (`tau_0`) filter used by `scar_gate`, capping injected context to the top-$k$ active clusters per bucket so prompts stay compact.
- **Read-only boundary:** The query pump can surface warnings and verified antidotes early, but final routing decisions (`ALLOW`, `WARN`, `ESCALATE`, `BLOCK`) remain exclusively governed by `ContextualGate` in `packages/scar_gate`.

### 3. Release 2 Entry Criteria

Implementation of `packages/mind` begins once:

1. `packages/scar_gate` v1.3 passes the 9-case stress benchmark and zero-amnesia re-index suite.
2. Offline calibration telemetry (`core.calibrator`) establishes baseline `tau_0` distributions for target local embedding models (`nomic-embed-text`, `qwen3-embedding`).
3. Structured `T0`/`T1`/`T2` promotion schemas are finalized against `core.schemas` without introducing breaking changes to `HandoffEvent`.
