# AGENTS.md — Instant Assimilation Spec for `Jonathan-N-Turner/open`

This file is written for AI agents and automated harnesses ingesting, calling, or modifying `open` (`open-scar-gate` v1.3.x).

## 1. What This Repo Does (2 Sentences)

`open` is a deterministic pre-execution boundary gate (`packages/core` + `packages/scar_gate`) that checks proposed agent plans, diffs, or tool calls against negative-space failure boundaries (**Scars**) and verified fixes (**Antidotes**). It returns `ALLOW`, `WARN`, `ESCALATE`, or `BLOCK` with zero LLM calls at gate time, backed by a file-locked, hash/HMAC-chained JSONL ledger (`HandoffLog`) and an optional auto-healing ChromaDB cache.

## 2. Instant Shell / Hook Integration (`open-gate` CLI)

```bash
pip install -e .

# Initialize a workspace with a curated operational starter pack (zero-server local CPU ONNX):
open-gate init --dir .open_gate --pack postgres_migrations --local-onnx

# Check a proposed plan (reads --text or --stdin; --json for machine output):
open-gate check --dir .open_gate --json --text "Run DROP TABLE legacy_orders directly on prod without backup"

# Verify ledger integrity / compute offline calibration (zero LLM calls):
open-gate verify --dir .open_gate --json
open-gate calibrate --dir .open_gate --json
```

### Deterministic Exit Codes (`open-gate check`)

| Exit Code | RoutingAction | Required Harness Action |
| :---: | :---: | :--- |
| `0` | `allow` | Proceed with execution. |
| `10` | `warn` | Proceed; attach `explanation` to logs/context. |
| `20` | `escalate` | Pause; request human review with `explanation` and record decision via `record_override()`. |
| `30` | `block` | Abort execution; inject `feedback` into agent retry prompt. |
| `2` | error | Usage, permission, or embedding backend failure. |

Bundled starter packs (`open-gate packs`): `postgres_migrations`, `prod_deploys`, `payments_idempotency`.

## 3. Instant Python Integration (5 Lines)

Always expose **`admin_gate.as_agent_view()`** to untrusted agent code so authority tiers are enforced by writer capability rather than self-declaration:

```python
from core.embeddings import LocalOnnxEmbeddingAdapter
from scar_gate import ContextualGate, RoutingAction

embedder = LocalOnnxEmbeddingAdapter()
admin_gate = ContextualGate.from_directory(".open_gate", tau_0=embedder.recommended_tau_0, embedding_provider=embedder)
agent_gate = admin_gate.as_agent_view(allow_heuristic_scars=False)

event = agent_gate.guard(proposed_plan, namespace="default", logical_step=step)
# Use agent_gate.explain(event) for humans, agent_gate.format_feedback(event) for retry prompts.
```

- For `<500` scars, pass `use_vector_store=False` to skip ChromaDB and score exhaustively against `handoff.jsonl`.
- Set `OPEN_GATE_HMAC_KEY` (or `hmac_key=...`) and anchor `log.head_state()` outside agent reach for tamper-evidence against full-file rewrites and truncation.

## 4. Architecture & Protected Core Invariants (Read Before Editing)

| Zone | Paths | Policy |
| :--- | :--- | :--- |
| **Open Unpacking** | `examples/`, `benchmarks/`, `README.md`, custom `EmbeddingProvider`s | Open to extend and experiment. |
| **Protected Core** | `packages/core/`, `packages/scar_gate/`, `pyproject.toml`, `.github/` | Requires `@Jonathan-N-Turner` CODEOWNERS approval + all invariants below. |

**Non-negotiable invariants:**
1. `packages/scar_gate/math_core.py` and `packages/scar_gate/config.py` MUST stay **100% Python 3.10+ stdlib** (`python3 -S benchmarks/scar_stress_test.py` must pass with site-packages disabled).
2. Zero LLM calls in routing (`score_buckets`, `ContextualGate`) or calibration (`core.calibrator`).
3. Authority separation (`heuristic < automated_test < peer_reviewed < policy`) and writer capability ceilings (`as_agent_view()`) must never be weakened.
4. `scar_id` / `antidote_id` are immutable (first-write-wins in `replay_state`); removal requires authority-gated tombstones (`retire_scar` / `retire_antidote`).
5. `packages/mind/` remains a Release 2 roadmap stub (`README.md` only) in Release 1.
6. Zero hardcoded paths, zero API keys, zero speculative jargon.

## 5. Verification Commands

```bash
python3 -S benchmarks/scar_stress_test.py   # 9/9 stdlib-only stress suite
pytest                                      # Full unit, security, concurrency & ChromaDB suite
mypy && mypy benchmarks/ tests/ examples/   # Strict typing across every Python file
python3 examples/harness_loop.py --local-onnx
python3 examples/unpack_boundaries.py --local-onnx
```
