# `open`

[![CI](https://github.com/Jonathan-N-Turner/open/actions/workflows/ci.yml/badge.svg)](https://github.com/Jonathan-N-Turner/open/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Typing: mypy strict](https://img.shields.io/badge/mypy-strict-brightgreen)

**Stop AI agents from repeating past mistakes — deterministically, with zero LLM calls at gate time.**

`open` is a lightweight Python boundary gate (`scar_gate` v1.3 + `core`) you place in front of an AI agent's diffs, shell commands, or tool calls. Instead of hoping an agent remembers a 400-line system prompt, `open` checks each proposed action against past failure boundaries (**Scars**) and verified fixes (**Antidotes**), returning a deterministic routing verdict (`ALLOW`, `WARN`, `ESCALATE`, or `BLOCK`) plus a tamper-evident JSONL audit log.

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
2. **Watch a full agent harness loop in 30 seconds:**
   ```bash
   pip install -e .
   python3 examples/harness_loop.py
   ```
   Watches a mock agent propose unsafe SQL -> get `BLOCK`ed with structured corrective feedback -> revise to parameterized SQL -> pass `ALLOW` -> survive a deleted ChromaDB folder with zero amnesia -> verify the SHA-256 audit log.
3. **Wire it into your own agent or CI pipeline (5 minutes):**
   Point [`ContextualGate.from_directory(".open_gate", ...)`](#plug-and-play-harness-integration) at local Ollama (`nomic-embed-text` or `qwen3-embedding`), calibrate `tau_0` on your repo (`benchmarks/calibrate_tau.py`), record 3–5 real past bugs/rules as `ScarRecord`s, and call `gate.guard(proposal)` before executing actions.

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

Drop `scar_gate` into any agent loop, CI check, or tool wrapper in 10 lines using [`ContextualGate.from_directory()`](packages/scar_gate/gate.py). It manages `handoff.jsonl` + the disposable ChromaDB cache automatically—and auto-rebuilds the cache from JSONL on startup if the cache directory is ever wiped:

```python
from core.embeddings import OllamaEmbeddingAdapter
from scar_gate import ContextualGate, RoutingAction

gate = ContextualGate.from_directory(
    ".open_gate",
    embedding_provider=OllamaEmbeddingAdapter("nomic-embed-text"),
)

event = gate.guard(proposed_patch, namespace="payments_api", logical_step=step)

if event.action == RoutingAction.BLOCK:
    retry_prompt = gate.format_feedback(event)  # Structured scar + verified mitigation guidance
elif event.action == RoutingAction.ESCALATE:
    approved = request_human_review(proposed_patch, gate.format_feedback(event))
    gate.record_override(
        artifact_id=event.artifact_id or "patch",
        override_action=RoutingAction.ALLOW if approved else RoutingAction.BLOCK,
        original_action=event.action,
        reason="Human reviewer decision",
    )
elif event.action in (RoutingAction.ALLOW, RoutingAction.WARN):
    apply_patch(proposed_patch)
```

Run the complete self-contained harness demo (block -> structured retry -> verified pass -> cache wipe -> zero-amnesia recovery -> offline calibration):

```bash
python3 examples/harness_loop.py
# Or against local Ollama:
python3 examples/harness_loop.py --ollama nomic-embed-text
```

---

## Only 3 Public Knobs (Plus Offline Calibration)

Most guardrails fail in practice because operators drift across a dozen poorly understood thresholds. `ContextualGate` exposes **3 public knobs** and locks internal math invariants inside `AdvancedConfig`:

| Knob | Default | What It Controls |
| :--- | :---: | :--- |
| `tau_0` | `0.35` | Baseline cosine noise floor for your embedding model (calibrated empirically, not guessed). |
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

## What to Expect If You Adopt This Code

Clear expectations save everyone time:

- **What ships in Release 1:**
  - An embeddable, strictly typed (`mypy --strict`) Python library (`packages/core` + `packages/scar_gate`) with deterministic math, Pydantic v2 contracts, hash-chained JSONL persistence, ChromaDB derived caching + automatic zero-amnesia re-indexing (`ContextualGate.from_directory`), structured retry feedback (`format_feedback`), an Ollama embedding adapter, an offline calibrator, and a runnable harness loop (`examples/harness_loop.py`).
- **What you wire in:**
  - **Call site:** Call `gate.guard(content)` / `gate.evaluate(candidate)` wherever your agent proposes a diff, shell command, deployment plan, or tool payload—and route on `ALLOW` / `WARN` / `ESCALATE` / `BLOCK`.
  - **Embeddings:** Point `OllamaEmbeddingAdapter` at a local Ollama model (`nomic-embed-text`, `qwen3-embedding`) or implement the 2-method `EmbeddingProvider` protocol for your own embedding endpoint. (`DeterministicHashEmbeddingProvider` is strictly for offline tests, not semantic matching.)
  - **Write-back loop:** Seed `ScarRecord`s from past postmortems, failed tests, or rejected PRs, and record verified fixes (`record_antidote`) and reviewer overrides (`record_override`) as your harness runs.
- **What this is NOT (yet):**
  - Not a standalone HTTP proxy server, SaaS dashboard, or drop-in IDE extension.
  - Does not call an LLM internally—routing and calibration are 100% deterministic math.
  - Complements—rather than replaces—sandboxes, compilers, linters, and deterministic tests.
  - `packages/mind` (automatic `T0`/`T1`/`T2` memory promotion and anticipatory query pump) is a documented **Release 2 roadmap stub** in [packages/mind/README.md](packages/mind/README.md), with zero unfinished code shipped in Release 1.

---

## Monorepo Layout

```text
open/
├── .github/workflows/ci.yml         # Python 3.10–3.12 CI: stdlib stress test, pytest, strict mypy, harness demo
├── pyproject.toml                   # Python >= 3.10, pydantic>=2.0, chromadb, pytest, mypy
├── README.md
├── packages/
│   ├── core/
│   │   ├── schemas.py               # Pydantic v2 contracts: CandidateArtifact, ScarRecord, AntidoteRecord, RoutingAction, HandoffEvent
│   │   ├── handoff_log.py           # Append-only SHA-256 hash-chained JSONL ledger + replay_state
│   │   ├── embeddings.py            # EmbeddingProvider protocol + OllamaEmbeddingAdapter
│   │   └── calibrator.py            # Offline JSONL telemetry reader (empirical tau_0 & override rates)
│   ├── scar_gate/
│   │   ├── config.py                # 3-knob GateConfig + locked AdvancedConfig (pure stdlib)
│   │   ├── math_core.py             # sharpened_sim, dual_clock_decay, deduplicate_scars, score_buckets (pure stdlib)
│   │   ├── gate.py                  # ContextualGate (v1.3): from_directory, guard, evaluate, format_feedback
│   │   └── store.py                 # ChromaDB derived cache (knowledge_live, scars_prior) + zero-amnesia JSONL re-index
│   └── mind/
│       └── README.md                # Release 2 roadmap stub: DIE v0.1 (T0/T1/T2 + anticipatory query pump)
├── examples/
│   └── harness_loop.py              # Plug-and-play propose -> guard -> feedback retry -> recovery harness demo
├── benchmarks/
│   ├── scar_stress_test.py          # Zero-dependency 9-case deterministic stress test
│   └── calibrate_tau.py             # Local Ollama baseline cosine calibration on real code diffs
└── tests/
    ├── test_math_core.py            # Decay, sharpening, deduplication, tie-breaker, authority-separation tests
    ├── test_gate_routing.py         # All 9 adversarial cases end-to-end via ContextualGate + calibrator
    └── test_store_reindex.py        # Ephemeral ChromaDB partition filtering + JSONL zero-amnesia re-index
```

### Verification Commands

```bash
python3 -S benchmarks/scar_stress_test.py   # 9/9 zero-dependency stdlib stress suite
pytest                                      # 30 unit, routing, calibration, and ChromaDB re-index tests
mypy && mypy benchmarks/ tests/ examples/   # Strict static typing across all 16 Python files
python3 examples/harness_loop.py            # End-to-end plug-and-play harness walkthrough
```

---

## Authors

Co-authored by **Jonathan-N-Turner** and **Antigravity**.
