# Contributing to `open`

Fork it, unpack it, stress-test it, break it in your own harness, and share what you find.

To keep the repository easy to explore **and** safe to depend on in production, contributions follow a **Two-Zone Model**.

---

## Zone 1: Open Unpacking & Extensions (Fast Path)

Everything outside the core math and contracts is designed to be forked, unpacked, benchmarked, and extended freely:

- **`examples/`** — New agent harness integrations (LangGraph, MCP hooks, CI gates, custom retry loops, operational scar packs).
- **`benchmarks/`** — Calibration studies across embedding models (`nomic-embed-text`, `qwen3-embedding`, ONNX, hosted embedders) and adversarial test suites.
- **Custom `EmbeddingProvider` adapters** — Any 2-method implementation (`embed`, `embed_batch`).
- **Documentation & telemetry reports** — Real-world `tau_0` distributions and override-rate findings.

---

## Zone 2: Protected Core (`packages/core/` & `packages/scar_gate/`)

Changes to `packages/core/`, `packages/scar_gate/`, `pyproject.toml`, or `.github/` require maintainer (`@Jonathan-N-Turner`) review and must preserve five non-negotiable invariants:

1. **Pure-stdlib `math_core` & `config`:** `packages/scar_gate/math_core.py` and `packages/scar_gate/config.py` must import only Python 3.10+ standard library modules so `python3 -S benchmarks/scar_stress_test.py` always runs with zero installed packages.
2. **Zero LLM calls at decision or calibration time:** Routing (`score_buckets` / `ContextualGate`) and offline calibration (`core.calibrator`) stay 100% deterministic.
3. **Authority separation cannot be weakened:** Lower-authority or unverified antidotes (`heuristic < automated_test < peer_reviewed < policy`) must never attenuate higher-authority scars.
4. **Append-only source of truth:** `HandoffLog` (hash-chained JSONL) remains authoritative; vector indexes (ChromaDB) remain strictly disposable derived caches with zero-amnesia recovery.
5. **Grounded engineering language:** Keep code, comments, and docs free of speculative metaphors, hardcoded paths, or API keys.

---

## Local Verification Before Opening a PR

All four checks run in CI across Python 3.10, 3.11, and 3.12:

```bash
python3 -S benchmarks/scar_stress_test.py     # 9/9 stdlib-only adversarial stress suite
pytest                                        # Full unit, routing, explain, and re-index suite
mypy && mypy benchmarks/ tests/ examples/     # Strict typing across every Python file
python3 examples/harness_loop.py              # End-to-end harness + zero-amnesia recovery
python3 examples/unpack_boundaries.py         # Authority, dual-clock, and bucket isolation proof
```

## Pull Request Workflow

1. Fork the repository and create a topic branch from `main`.
2. Keep PRs focused—separate example/benchmark additions from core math changes.
3. Fill out the PR checklist and note whether the PR modifies the protected core.
