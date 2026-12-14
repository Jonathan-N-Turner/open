## Summary

<!-- What does this PR change and why? -->

## Scope

- [ ] **Open Unpacking / Extension** (`examples/`, `benchmarks/`, docs, tests)
- [ ] **Protected Core** (`packages/core/`, `packages/scar_gate/`, `pyproject.toml`, `.github/`)

## Verification Checklist

- [ ] `python3 -S benchmarks/scar_stress_test.py` passes (9/9 stdlib-only)
- [ ] `pytest` passes
- [ ] `mypy && mypy benchmarks/ tests/ examples/` passes with 0 errors
- [ ] `python3 examples/harness_loop.py` and `python3 examples/unpack_boundaries.py` pass
- [ ] Preserves core invariants (zero LLM calls at gate time, authority separation intact, append-only JSONL source of truth, no hardcoded paths/keys)
