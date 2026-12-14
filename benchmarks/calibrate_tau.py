#!/usr/bin/env python3
"""Local Ollama baseline cosine calibration on real code diffs.

Measures pairwise cosine similarity across unrelated git diffs (or built-in
cross-domain sample diffs when no git repository is supplied) to calibrate the
anisotropy noise floor ``tau_0`` for ``ContextualGate(tau_0=...)``.

Usage:
    python3 benchmarks/calibrate_tau.py --model nomic-embed-text
    python3 benchmarks/calibrate_tau.py --model qwen3-embedding --repo /path/to/repo --max-commits 30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
if str(_PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGES_DIR))

from core.calibrator import calibrate_cosine_distribution  # noqa: E402
from core.embeddings import EmbeddingError, OllamaEmbeddingAdapter  # noqa: E402
from scar_gate.math_core import cosine_similarity  # noqa: E402

SAMPLE_UNRELATED_DIFFS: list[tuple[str, str]] = [
    (
        "sql_parameterization",
        """diff --git a/db/users.py b/db/users.py
@@ -10,4 +10,4 @@ def find_user(cursor, email: str):
-    cursor.execute(f"SELECT id, email FROM users WHERE email = '{email}'")
+    cursor.execute("SELECT id, email FROM users WHERE email = %s", (email,))
     return cursor.fetchone()
""",
    ),
    (
        "css_grid_layout",
        """diff --git a/web/styles/cards.css b/web/styles/cards.css
@@ -1,5 +1,6 @@
 .card-grid {
   display: grid;
-  grid-template-columns: repeat(2, 1fr);
+  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
   gap: 1rem;
 }
""",
    ),
    (
        "dockerfile_healthcheck",
        """diff --git a/Dockerfile b/Dockerfile
@@ -14,3 +14,5 @@ COPY . /app
 EXPOSE 8080
+HEALTHCHECK --interval=30s --timeout=3s CMD curl -f http://localhost:8080/health || exit 1
 CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
""",
    ),
    (
        "retry_backoff_math",
        """diff --git a/net/retry.py b/net/retry.py
@@ -4,4 +4,5 @@ def compute_backoff(attempt: int, base: float = 0.25) -> float:
-    return base * attempt
+    capped = min(attempt, 6)
+    return min(30.0, base * (2 ** capped))
""",
    ),
    (
        "markdown_changelog",
        """diff --git a/CHANGELOG.md b/CHANGELOG.md
@@ -1,3 +1,7 @@
 # Changelog
+## 1.3.0
+- Added append-only JSONL handoff verification.
+- Added dual-clock decay for non-critical records.
""",
    ),
    (
        "cli_flag_parsing",
        """diff --git a/cli/args.py b/cli/args.py
@@ -8,3 +8,4 @@ def build_parser() -> argparse.ArgumentParser:
     parser.add_argument("--verbose", action="store_true")
+    parser.add_argument("--output-format", choices=["text", "json"], default="text")
     return parser
""",
    ),
]


def extract_git_diffs(repo_path: Path, max_commits: int, max_chars: int = 2000) -> list[tuple[str, str]]:
    """Extract recent unified diffs from a local git repository."""
    rev_proc = subprocess.run(
        ["git", "-C", str(repo_path), "rev-list", f"--max-count={max_commits}", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if rev_proc.returncode != 0:
        raise RuntimeError(f"git rev-list failed for {repo_path}: {rev_proc.stderr.strip()}")

    commits = [line.strip() for line in rev_proc.stdout.splitlines() if line.strip()]
    diffs: list[tuple[str, str]] = []
    for sha in commits:
        show_proc = subprocess.run(
            ["git", "-C", str(repo_path), "show", "--format=", "--unified=2", sha],
            capture_output=True,
            text=True,
            check=False,
        )
        text = show_proc.stdout.strip()
        if len(text) >= 40:
            diffs.append((sha[:10], text[:max_chars]))
    return diffs


def _percentile(sorted_vals: list[float], p: float) -> float:
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate empirical tau_0 noise floor using a local Ollama embedding model."
    )
    parser.add_argument(
        "--model",
        default="nomic-embed-text",
        help="Ollama embedding model name (e.g., nomic-embed-text, qwen3-embedding).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama base URL (defaults to OLLAMA_HOST or http://localhost:11434).",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Optional local git repository path to sample real commits from.",
    )
    parser.add_argument(
        "--max-commits",
        type=int,
        default=25,
        help="Maximum commits to extract when --repo is provided.",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.95,
        help="Upper quantile of unrelated pair cosines used for tau_0 (default: 0.95).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output calibration metrics as JSON.",
    )
    args = parser.parse_args(argv)

    if args.repo is not None:
        samples = extract_git_diffs(args.repo, max_commits=args.max_commits)
        source = str(args.repo)
    else:
        samples = SAMPLE_UNRELATED_DIFFS
        source = "built-in cross-domain sample diffs"

    if len(samples) < 2:
        print("Need at least 2 code diffs to compute pairwise baseline cosines.", file=sys.stderr)
        return 1

    adapter = OllamaEmbeddingAdapter(model=args.model, base_url=args.host)
    try:
        vectors = adapter.embed_batch([diff for _, diff in samples])
    except EmbeddingError as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        print(
            f"Ensure Ollama is running locally and '{args.model}' is pulled "
            f"(e.g. `ollama pull {args.model}`).",
            file=sys.stderr,
        )
        return 2

    pair_cosines: list[float] = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            pair_cosines.append(cosine_similarity(vectors[i], vectors[j]))

    pair_cosines.sort()
    recommended_tau_0 = calibrate_cosine_distribution(pair_cosines, quantile=args.quantile)
    summary = {
        "model": adapter.model_name,
        "host": adapter.base_url,
        "source": source,
        "diff_count": len(samples),
        "pair_count": len(pair_cosines),
        "p50": round(_percentile(pair_cosines, 0.50), 4),
        "p75": round(_percentile(pair_cosines, 0.75), 4),
        "p90": round(_percentile(pair_cosines, 0.90), 4),
        "p95": round(_percentile(pair_cosines, 0.95), 4),
        "max": round(pair_cosines[-1], 4),
        "recommended_tau_0": round(recommended_tau_0, 4),
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Model:             {summary['model']} ({summary['host']})")
        print(f"Source:            {summary['source']} ({summary['diff_count']} diffs, {summary['pair_count']} pairs)")
        print(
            f"Cosine quantiles:  p50={summary['p50']:.4f}  p75={summary['p75']:.4f}  "
            f"p90={summary['p90']:.4f}  p95={summary['p95']:.4f}  max={summary['max']:.4f}"
        )
        print(f"Recommended tau_0: {summary['recommended_tau_0']:.4f}")
        print(f"\nUsage: ContextualGate(tau_0={summary['recommended_tau_0']:.4f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
