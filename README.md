# `open` — Negative-Space Memory & Dyadic Boundary Architecture (v1.3)

Deterministic routing and boundary enforcement for agentic systems.

Most retrieval-augmented memory systems store only **positive examples** (what worked before). When an agent approaches a known failure mode—an unsafe SQL string interpolation, a destructive migration lock, or a violated API contract—storing only past fixes leaves the bad pattern semantically close to future prompts.

**`open` implements two complementary primitives:**

1. **Negative-Space Memory:** Pair live positive knowledge (`knowledge_live`) with explicit failure boundaries (`scars_prior`). Each failure mode is recorded as a typed `ScarRecord` with severity, bucket, and provenance authority; proven mitigations are recorded as verified `AntidoteRecord`s.
2. **Dyadic Boundary Architecture:** Separate **evidence** from **authority**, and separate **durable truth** from **derived retrieval**:
   - **Append-only source of truth:** Every scar, antidote, gate decision, and human override is sealed into an immutable, hash-chained JSONL `HandoffLog`. Vector indexes (ChromaDB) are disposable derived caches that rebuild deterministically with **zero amnesia**.
   - **Authority separation:** Lower-authority claims (`heuristic`) cannot attenuate higher-authority boundaries (`peer_reviewed`, `policy`).
   - **Anisotropy & flooding resistance:** Baseline noise-floor sharpening (`tau_0`), dual-clock aging (wall-clock + logical steps), deterministic cluster deduplication, bucket isolation, and conservative boundary tie-breaking.

---

## 30-Second Quickstart

### 1. Run the zero-dependency 9-case stress test (Python 3.10+ stdlib only)

```bash
python3 benchmarks/scar_stress_test.py
```

No `pip install`, no vector database, and no local model server required—this exercises the production `scar_gate.math_core` engine directly across all 9 adversarial boundary scenarios.

### 2. Install & evaluate candidates with `ContextualGate`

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
    ScarRecord,
)
from scar_gate import ContextualGate, RoutingAction

log = HandoffLog("handoff_audit.jsonl")
embedder = DeterministicHashEmbeddingProvider()  # or OllamaEmbeddingAdapter("nomic-embed-text")

gate = ContextualGate(
    tau_0=0.35,          # Knob 1: empirical cosine noise floor
    sensitivity=0.50,    # Knob 2: risk strictness in (0, 1]
    half_life_days=30.0, # Knob 3: calendar half-life for dual-clock decay
    handoff_log=log,
    embedding_provider=embedder,
)

scar = gate.record_scar(
    ScarRecord(
        scar_id="scar_sql_concat",
        summary="String-interpolated SQL query in user lookup",
        failure_mode="SQL injection via f-string query construction",
        bucket="security",
        severity=0.92,
        authority=AuthorityTier.PEER_REVIEWED,
    )
)

decision = gate.evaluate(
    CandidateArtifact(
        artifact_id="diff_001",
        content="String-interpolated SQL query in user lookup\nSQL injection via f-string query construction",
    )
)
assert decision.action == RoutingAction.BLOCK
assert log.verify_integrity()
```

### 3. Calibrate `tau_0` locally with Ollama (optional)

```bash
python3 benchmarks/calibrate_tau.py --model nomic-embed-text
# Or against your own repository's real git diffs:
python3 benchmarks/calibrate_tau.py --model qwen3-embedding --repo /path/to/repo
```

Offline calibration from historical JSONL logs requires zero LLM calls:

```python
from core.calibrator import calibrate_from_log

report = calibrate_from_log(log)
print(report.empirical_tau_0, report.override_rate)
```

---

## Monorepo Layout (Release 1)

```text
open/
├── pyproject.toml                   # Python >= 3.10, pydantic>=2.0, chromadb, pytest, mypy
├── README.md
├── packages/
│   ├── core/
│   │   ├── schemas.py               # Pydantic v2 models: CandidateArtifact, ScarRecord, AntidoteRecord, RoutingAction, HandoffEvent
│   │   ├── handoff_log.py           # Append-only hash-chained JSONL ledger + state replay
│   │   ├── embeddings.py            # EmbeddingProvider protocol + OllamaEmbeddingAdapter
│   │   └── calibrator.py            # Offline JSONL telemetry reader (empirical tau_0 & override rates)
│   ├── scar_gate/
│   │   ├── config.py                # 3-knob GateConfig + locked AdvancedConfig
│   │   ├── math_core.py             # Pure-stdlib sharpened_sim, dual_clock_decay, deduplicate_scars, score_buckets
│   │   ├── gate.py                  # ContextualGate (v1.3)
│   │   └── store.py                 # ChromaDB derived cache (knowledge_live, scars_prior) + JSONL re-index
│   └── mind/
│       └── README.md                # Release 2 roadmap stub: DIE v0.1 (T0/T1/T2 upserts + anticipatory query pump)
├── benchmarks/
│   ├── scar_stress_test.py          # Zero-dependency 9-case deterministic stress test
│   └── calibrate_tau.py             # Local Ollama baseline cosine calibration on real code diffs
└── tests/
    ├── test_math_core.py            # Decay, sharpening, deduplication, tie-breaker, authority-separation tests
    ├── test_gate_routing.py         # All 9 adversarial cases end-to-end via ContextualGate
    └── test_store_reindex.py        # Ephemeral ChromaDB partition filtering + JSONL zero-amnesia re-index
```

---

## v1.3 Math & Invariants Summary

- **Anisotropy sharpening (`sharpened_sim`):** Subtracts calibrated baseline floor $\tau_0$ and raises normalized similarity to $\gamma = 2.0$, eliminating false positives from dense embedding anisotropy.
- **Dual-clock decay (`dual_clock_decay`):** Combines calendar elapsed days ($T_{1/2}$) and logical step count ($L_{1/2}$) so inactive repositories do not prematurely forget and high-churn repositories age appropriately. Critical scars (`severity >= 0.90`) retain a strict decay floor (`0.82`).
- **Flood resistance (`deduplicate_scars`):** Deterministically clusters near-duplicate scars (cosine $\ge 0.92$) within each bucket with a logarithmic corroboration cap (`1.25x`), preventing duplicate-log flooding from forcing spurious blocks.
- **Authority separation & bucket isolation (`score_buckets`):** Antidotes never cross-attenuate unrelated buckets, and lower-authority or unverified antidotes are rejected and logged rather than silently reducing scar pressure.
- **Conservative tie-breaking:** Scores within `tie_breaker_margin` (`0.05`) below the blocking threshold route to `ESCALATE` rather than silently downgrading to `WARN` or `ALLOW`.

---

## Credits

Co-authored by **Jonathan-N-Turner** and **Antigravity**.
