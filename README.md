# `open`

[![CI](https://github.com/Jonathan-N-Turner/open/actions/workflows/ci.yml/badge.svg)](https://github.com/Jonathan-N-Turner/open/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Typing: mypy strict](https://img.shields.io/badge/mypy-strict-brightgreen)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Stop AI agents from repeating past mistakes — deterministically, with zero LLM calls at gate time.**

`open` is a lightweight Python boundary gate (`scar_gate` v1.3 + `core`) you place in front of an AI agent's action plans, diffs, or tool calls. Instead of hoping an agent remembers a 400-line system prompt (or trusting an agent not to talk itself past a rule), `open` checks each proposed action against past failure boundaries (**Scars**) and verified fixes (**Antidotes**), returning a deterministic routing verdict (`ALLOW`, `WARN`, `ESCALATE`, or `BLOCK`), a plain-English explanation (`gate.explain(event)`), and a tamper-evident JSONL audit log.

---

## Why This Exists (vs. System Prompts, Plain RAG, or LLM Judges)

| Approach | What Goes Wrong in Production | How `open` v1.3 Solves It |
| :--- | :--- | :--- |
| **Long system prompt / rules file** | Compliance drops as context grows; no structured audit log; agent can rationalize past rules | Failure boundaries live outside the prompt and only trigger when similarity exceeds calibrated noise floor `tau_0` |
| **Plain positive-only RAG** | Stores fixes, not failure boundaries; dense embedding anisotropy triggers false alarms; wiping ChromaDB causes amnesia | Pairs `scars_prior` + `knowledge_live`, applies `sharpened_sim`, and auto-rebuilds ChromaDB from append-only `handoff.jsonl` |
| **LLM-as-a-judge guardrail** | Slow, costly per step, non-deterministic, and vulnerable to prompt injection | Pure deterministic math (`math_core` is 100% Python stdlib); zero LLM calls during routing or calibration |
| **Flat agent self-memory** | Agent logs its own "fixed it" note and silently bypasses a security rule | **Authority separation**: `heuristic` claims cannot attenuate `peer_reviewed` or `policy` boundaries |

---

## What to Do First (If You Just Found This Repo)

1. **Test the math in 10 seconds (zero dependencies):**
   ```bash
   python3 -S benchmarks/scar_stress_test.py
   ```
   Proves all 9 adversarial boundary scenarios (noise-floor rejection, self-attestation spoofing, scar flooding, dual-clock decay, critical policy floor, cross-bucket isolation, tie-breaking) using only Python 3.10+ stdlib.
2. **Watch a full agent harness loop in 30 seconds (with zero-server local ONNX or offline mode):**
   ```bash
   pip install -e .
   python3 examples/harness_loop.py --local-onnx        # Zero-server local CPU semantic embeddings
   python3 examples/unpack_boundaries.py --local-onnx   # Plain-English explain() on authority, decay & buckets
   ```
   *(Drop `--local-onnx` for instant offline execution without downloading the ~79 MB ONNX model, or pass `--ollama nomic-embed-text`.)*
3. **Wire it into your own agent or CI pipeline (5 minutes):**
   Use [`ContextualGate.from_directory(".open_gate", ...)`](#plug-and-play-harness-integration) with `LocalOnnxEmbeddingAdapter()` (zero server) or `OllamaEmbeddingAdapter("nomic-embed-text")`. For small static scar sets (<500 boundaries), pass `use_vector_store=False` to skip ChromaDB altogether and run purely against `handoff.jsonl`.

---

## Architecture: Negative-Space Memory & Dyadic Boundary

1. **Negative-Space Memory:** Track explicit failure boundaries (`ScarRecord`s in `scars_prior`) alongside verified mitigations (`AntidoteRecord`s in `knowledge_live`).
2. **Dyadic Boundary Architecture:** Enforce two hard separations:
   - **Evidence vs. Authority:** A low-authority `heuristic` self-claim can never attenuate a `peer_reviewed` or `policy` scar.
   - **Durable Truth vs. Disposable Retrieval:** Every scar, antidote, decision, and human override is sealed in an append-only, SHA-256 hash-chained JSONL ledger (`HandoffLog`). Vector indexes (ChromaDB) are strictly derived caches—wipe the database and rebuild from JSONL with **zero amnesia**.

```mermaid
flowchart LR
    C["CandidateArtifact (diff / plan / tool payload)"] --> M["scar_gate.math_core\nsharpened_sim + dual_clock_decay + deduplicate_scars"]
    SP[("scars_prior\n(Derived Cache)")] --> M
    KL[("knowledge_live\n(Verified Antidotes)")] --> M
    M --> A["Authority Separation &\nIsolated Bucket Scoring"]
    A --> R{"RoutingAction\nALLOW | WARN | ESCALATE | BLOCK"}
    R --> L[("HandoffLog (JSONL)\nAppend-Only Source of Truth")]
    L -. "Zero-Amnesia Re-index" .-> SP
    L -. "Zero-Amnesia Re-index" .-> KL
    L -. "Offline Calibration\n(Zero LLM Calls)" .-> CAL["core.calibrator\nEmpirical tau_0 & Override Rates"]
```

---

## Live Output: 9-Case Zero-Dependency Stress Test

```bash
python3 -S benchmarks/scar_stress_test.py
```

```text
 #  Case                                        Expected   Actual     Pressure  Status
--------------------------------------------------------------------------------------
 1  clean_baseline                              allow      allow        0.0000  PASS
 2  anisotropy_noise_floor                      allow      allow        0.0213  PASS
 3  direct_high_severity_block                  block      block        0.7656  PASS
 4  authorized_antidote_mitigation              allow      allow        0.0764  PASS
 5  authority_separation_attack                 block      block        0.8342  PASS
 6  scar_flooding_deduplication                 allow      allow        0.1740  PASS
 7  dual_clock_stale_decay                      allow      allow        0.0206  PASS
 8  critical_policy_persistence                 block      block        0.7549  PASS
 9  boundary_tie_breaker_and_bucket_isolation   escalate   escalate     0.7007  PASS
--------------------------------------------------------------------------------------
Result: 9/9 stress cases passed.
```

---

## 9 Failure Modes `scar_gate` Handles Out of the Box

| # | Scenario | How Naive Vector Guardrails Break | How `open` v1.3 Responds |
| :-: | :--- | :--- | :--- |
| **1** | **Clean baseline** | Spurious matches slow down routine work | `ALLOW` (`0.0000` pressure) |
| **2** | **Embedding anisotropy noise** | Unrelated code has cosine `0.30–0.45`, causing constant false alarms | `sharpened_sim` zeroes `<= tau_0` and squares normalized signal -> `ALLOW` |
| **3** | **Repeated known defect** | Positive-only RAG misses the bad pattern | High-severity scar match -> `BLOCK` |
| **4** | **Verified mitigation applied** | Rigid blocklists trap valid fixes | Same-or-higher authority verified `AntidoteRecord` attenuates scar -> `ALLOW` |
| **5** | **Self-attestation spoofing** | Agent writes a heuristic note claiming the issue is safe | Authority separation rejects `heuristic < policy` and logs rejection -> `BLOCK` |
| **6** | **Scar flooding / log spam** | 15 copies of a minor CI warning sum up into a false outage | `deduplicate_scars` collapses cluster with `1.25x` cap -> `ALLOW` |
| **7** | **Stale non-critical history** | Old temporary workarounds permanently block future changes | `dual_clock_decay` ages non-critical scars by wall time + logical steps -> `ALLOW` |
| **8** | **Aged critical security invariant** | Time-based decay silently forgets hard policy rules | Critical scars (`severity >= 0.90`) hold an `0.82` decay floor -> `BLOCK` |
| **9** | **Borderline ambiguity & cross-bucket bleed** | Unrelated fix clears a data-integrity risk; borderline scores silently pass | Strict bucket isolation + conservative margin tie-breaker -> `ESCALATE` |

---

## 30-Second Python Walkthrough

Install the workspace and watch **block -> spoof rejected -> verified fix cleared -> audit chain verified** in one run:

```bash
pip install -e ".[dev]"
pytest
```

```python
from core.embeddings import DeterministicHashEmbeddingProvider
from core.handoff_log import HandoffLog
from core.schemas import (
    AntidoteRecord,
    AuthorityTier,
    CandidateArtifact,
    RoutingAction,
    ScarRecord,
)
from scar_gate import ContextualGate

log = HandoffLog("handoff_audit.jsonl")
embedder = DeterministicHashEmbeddingProvider()  # Use OllamaEmbeddingAdapter in production

gate = ContextualGate(
    tau_0=0.35,           # Knob 1: calibrated cosine noise floor
    sensitivity=0.50,     # Knob 2: risk strictness in (0, 1]
    half_life_days=30.0,  # Knob 3: calendar half-life for dual-clock decay
    handoff_log=log,
    embedding_provider=embedder,
)

# 1. Record a peer-reviewed failure boundary
gate.record_scar(
    ScarRecord(
        scar_id="scar_sql_concat",
        summary="String-interpolated SQL query in user lookup",
        failure_mode="SQL injection via f-string query construction",
        bucket="security",
        severity=0.92,
        authority=AuthorityTier.PEER_REVIEWED,
    )
)

# 2. Bad candidate triggers BLOCK
bad = CandidateArtifact(
    artifact_id="diff_bad",
    content="String-interpolated SQL query in user lookup\nSQL injection via f-string query construction",
)
assert gate.evaluate(bad).action == RoutingAction.BLOCK

# 3. A low-authority heuristic self-claim CANNOT bypass a peer-reviewed scar
gate.record_antidote(
    AntidoteRecord(
        antidote_id="anti_untrusted_claim",
        summary="String-interpolated SQL query in user lookup",
        mitigation="SQL injection via f-string query construction",
        bucket="security",
        target_scar_id="scar_sql_concat",
        authority=AuthorityTier.HEURISTIC,
        verified=True,
    )
)
spoof_decision = gate.evaluate(bad)
assert spoof_decision.action == RoutingAction.BLOCK
assert "anti_untrusted_claim" in spoof_decision.bucket_breakdowns[0].rejected_antidote_ids

# 4. A peer-reviewed verified mitigation DOES clear the boundary
gate.record_antidote(
    AntidoteRecord(
        antidote_id="anti_parameterized_sql",
        summary="String-interpolated SQL query in user lookup",
        mitigation="SQL injection via f-string query construction",
        bucket="security",
        target_scar_id="scar_sql_concat",
        authority=AuthorityTier.PEER_REVIEWED,
        verified=True,
    )
)
assert gate.evaluate(bad).action == RoutingAction.ALLOW
assert log.verify_integrity()
```

---

## Plug-and-Play Harness Integration

Drop `scar_gate` into any agent loop, CI check, or tool wrapper in 10 lines using [`ContextualGate.from_directory()`](packages/scar_gate/gate.py). It manages `handoff.jsonl` + the disposable ChromaDB cache automatically—and self-heals from JSONL on startup if the cache directory is ever wiped or corrupted:

```python
from core.embeddings import LocalOnnxEmbeddingAdapter  # Zero server; or OllamaEmbeddingAdapter("nomic-embed-text")
from scar_gate import ContextualGate, RoutingAction

embedder = LocalOnnxEmbeddingAdapter()
gate = ContextualGate.from_directory(
    ".open_gate",
    tau_0=embedder.recommended_tau_0,   # 0.15 for MiniLM; calibrate for Ollama models
    embedding_provider=embedder,
    use_vector_store=True,              # Set False for <500 scars to skip ChromaDB altogether
)

event = gate.guard(proposed_plan, namespace="payments_api", logical_step=step)
print(gate.explain(event))              # Plain-English narrative for logs or human reviewers

if event.action == RoutingAction.BLOCK:
    retry_prompt = gate.format_feedback(event)  # Structured scar + verified mitigation guidance
elif event.action == RoutingAction.ESCALATE:
    approved = request_human_review(proposed_plan, gate.explain(event))
    gate.record_override(
        artifact_id=event.artifact_id or "plan",
        override_action=RoutingAction.ALLOW if approved else RoutingAction.BLOCK,
        original_action=event.action,
        reason="Human reviewer decision",
    )
elif event.action in (RoutingAction.ALLOW, RoutingAction.WARN):
    execute_plan(proposed_plan)
```

Run the self-contained demos (zero-server local ONNX, local Ollama, or fast offline lexical mode):

```bash
python3 examples/harness_loop.py --local-onnx
python3 examples/unpack_boundaries.py --local-onnx
```

---

## Only 3 Public Knobs (Plus Offline Calibration)

Most guardrails fail in practice because operators drift across a dozen poorly understood thresholds. `ContextualGate` exposes **3 public knobs** and locks internal math invariants inside `AdvancedConfig`:

| Knob | Default | What It Controls |
| :--- | :---: | :--- |
| `tau_0` | `0.35` | Baseline cosine noise floor for your embedding model (`0.15` for `LocalOnnxEmbeddingAdapter`; calibrate for Ollama models). |
| `sensitivity` | `0.50` | Risk strictness in `(0, 1]`. Maps deterministically to `block_threshold` and `warn_threshold`. |
| `half_life_days` | `30.0` | Calendar half-life paired with logical step decay so idle repos don't forget prematurely and active repos don't stay stale. |

### Calibrate `tau_0` for Your Local Embedding Model

Different embedding models have wildly different baseline cosine distributions for unrelated code. Calibrate `tau_0` locally against real commits with Ollama (`nomic-embed-text` or `qwen3-embedding`):

```bash
python3 benchmarks/calibrate_tau.py --model nomic-embed-text --repo /path/to/your/repo
```

Once your gate is logging real decisions and human overrides, compute updated empirical `tau_0` and override telemetry completely offline (zero LLM calls):

```python
from core.calibrator import calibrate_from_log

report = calibrate_from_log(log)
print(report.empirical_tau_0, report.override_rate, report.recommended_sensitivity_delta)
```

---

## When to Use `open` (and When to Use a Linter Instead)

Clear expectations save everyone time:

- **Where `open` shines:** **Operational, architectural, and plan-level negative-space memory**—preventing autonomous agents from repeating known institutional mistakes (destructive prod migrations, non-idempotent payment retries, un-drained deploys, auth bypasses) while blocking them from self-approving past `peer_reviewed` or `policy` rules.
- **Where static tools win:** Raw syntactic/structural checks (secret regexes, AST patterns, Semgrep rules, type checkers) should remain deterministic linters—embeddings naturally see similar vocabulary in vulnerable vs. fixed raw syntax. Use `open` *alongside* linters and sandboxes, not instead of them.
- **Right-sizing storage:** If you only maintain a handful to a few hundred scars, pass `use_vector_store=False` to skip ChromaDB and run purely in-memory backed by append-only `handoff.jsonl`. Turn on ChromaDB when scaling to large multi-namespace boundary histories.
- **Embedding choices:**
  - `LocalOnnxEmbeddingAdapter()` — zero-server local CPU semantic embeddings (`all-MiniLM-L6-v2`, reuses ChromaDB's ONNX runtime).
  - `OllamaEmbeddingAdapter("nomic-embed-text" | "qwen3-embedding")` — local Ollama server for code-focused embeddings.
  - `EmbeddingProvider` protocol — 2-method interface for any custom or hosted embedder.
  - `DeterministicHashEmbeddingProvider` — strictly for fast offline unit tests, not semantic matching.
- **Release 1 scope boundaries:**
  - Embeddable Python library (not a hosted HTTP proxy or IDE plugin).
  - `packages/mind` (automatic `T0`/`T1`/`T2` memory promotion and anticipatory query pump) is a documented **Release 2 roadmap stub** in [packages/mind/README.md](packages/mind/README.md), with zero unfinished code shipped in Release 1.

---

## Monorepo Layout

```text
open/
├── .github/workflows/ci.yml         # Python 3.10–3.12 CI: stdlib stress test, pytest, strict mypy, examples
├── LICENSE                          # MIT License
├── pyproject.toml                   # Python >= 3.10, pydantic>=2.0, chromadb, pytest, mypy
├── README.md
├── packages/
│   ├── core/
│   │   ├── schemas.py               # Pydantic v2 contracts: CandidateArtifact, ScarRecord, AntidoteRecord, RoutingAction, HandoffEvent
│   │   ├── handoff_log.py           # Append-only SHA-256 hash-chained JSONL ledger + replay_state
│   │   ├── embeddings.py            # EmbeddingProvider, LocalOnnxEmbeddingAdapter, OllamaEmbeddingAdapter
│   │   └── calibrator.py            # Offline JSONL telemetry reader (empirical tau_0 & override rates)
│   ├── scar_gate/
│   │   ├── config.py                # 3-knob GateConfig + locked AdvancedConfig (pure stdlib)
│   │   ├── math_core.py             # sharpened_sim, dual_clock_decay, deduplicate_scars, score_buckets (pure stdlib)
│   │   ├── gate.py                  # ContextualGate (v1.3): from_directory, guard, evaluate, format_feedback, explain
│   │   └── store.py                 # ChromaDB derived cache (knowledge_live, scars_prior) + zero-amnesia JSONL re-index
│   └── mind/
│       └── README.md                # Release 2 roadmap stub: DIE v0.1 (T0/T1/T2 + anticipatory query pump)
├── examples/
│   ├── harness_loop.py              # Plug-and-play propose -> guard -> feedback retry -> recovery harness demo
│   └── unpack_boundaries.py         # Authority separation, dual-clock decay & bucket isolation with plain-English explain()
├── benchmarks/
│   ├── scar_stress_test.py          # Zero-dependency 9-case deterministic stress test
│   └── calibrate_tau.py             # Local Ollama baseline cosine calibration on real code diffs
└── tests/
    ├── test_math_core.py            # Decay, sharpening, deduplication, tie-breaker, authority-separation tests
    ├── test_gate_routing.py         # All 9 adversarial cases, explain(), LocalOnnxEmbeddingAdapter & calibrator tests
    └── test_store_reindex.py        # Ephemeral ChromaDB partition filtering + JSONL zero-amnesia & corruption recovery
```

### Verification Commands

```bash
python3 -S benchmarks/scar_stress_test.py   # 9/9 zero-dependency stdlib stress suite
pytest                                      # 32 unit, routing, explain, calibration & ChromaDB recovery tests
mypy && mypy benchmarks/ tests/ examples/   # Strict static typing across all 17 Python files
python3 examples/harness_loop.py            # End-to-end plug-and-play harness walkthrough
python3 examples/unpack_boundaries.py       # Authority, decay & bucket isolation with gate.explain()
```

---

## License & Authors

Licensed under the [MIT License](LICENSE). Co-authored by **Jonathan-N-Turner** and **Antigravity**.

