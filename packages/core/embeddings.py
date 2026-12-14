"""EmbeddingProvider protocol and local Ollama embedding adapter."""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider fails to return a valid vector."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal protocol implemented by all embedding backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""
        ...

    def embed(self, text: str) -> list[float]:
        """Compute a dense embedding vector for a single text input."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Compute dense embedding vectors for a sequence of texts."""
        ...


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return [0.0 for _ in vector]
    return [float(v) / norm for v in vector]


class OllamaEmbeddingAdapter:
    """Zero-dependency HTTP adapter for local Ollama embedding models.

    Supports models such as ``nomic-embed-text`` and ``qwen3-embedding``.
    Uses Ollama's ``/api/embed`` batch endpoint with automatic fallback to the
    legacy ``/api/embeddings`` endpoint for older local servers.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        normalize: bool = True,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        resolved_url = base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        self._model = model
        self._base_url = resolved_url.rstrip("/")
        self._timeout = timeout_seconds
        self._normalize = normalize

    @property
    def model_name(self) -> str:
        """Configured Ollama embedding model name."""
        return self._model

    @property
    def base_url(self) -> str:
        """Resolved Ollama server base URL."""
        return self._base_url

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise EmbeddingError(
                f"Ollama HTTP {exc.code} at {path} for model '{self._model}': {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise EmbeddingError(
                f"Unable to reach Ollama at {self._base_url}: {exc.reason}"
            ) from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EmbeddingError(f"Invalid JSON from Ollama at {path}") from exc
        if not isinstance(parsed, dict):
            raise EmbeddingError(f"Unexpected Ollama response shape at {path}")
        return parsed

    def _embed_legacy_single(self, text: str) -> list[float]:
        data = self._post_json(
            "/api/embeddings",
            {"model": self._model, "prompt": text},
        )
        raw_vec = data.get("embedding")
        if not isinstance(raw_vec, list) or not raw_vec:
            raise EmbeddingError(f"Ollama /api/embeddings returned no vector for '{self._model}'")
        vector = [float(x) for x in raw_vec]
        return _l2_normalize(vector) if self._normalize else vector

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts using Ollama's ``/api/embed`` endpoint."""
        if not texts:
            return []
        try:
            data = self._post_json(
                "/api/embed",
                {"model": self._model, "input": list(texts)},
            )
        except EmbeddingError as exc:
            if "HTTP 404" in str(exc):
                return [self._embed_legacy_single(t) for t in texts]
            raise

        raw_embeddings = data.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
            raise EmbeddingError(
                f"Ollama /api/embed returned {len(raw_embeddings) if isinstance(raw_embeddings, list) else 0} "
                f"vectors for {len(texts)} inputs"
            )
        vectors: list[list[float]] = []
        for item in raw_embeddings:
            if not isinstance(item, list) or not item:
                raise EmbeddingError("Ollama returned an empty embedding vector")
            vec = [float(x) for x in item]
            vectors.append(_l2_normalize(vec) if self._normalize else vec)
        return vectors

    def embed(self, text: str) -> list[float]:
        """Embed a single text string."""
        return self.embed_batch([text])[0]


class DeterministicHashEmbeddingProvider:
    """Deterministic character n-gram hash projection for offline testing.

    Intended strictly for reproducible unit tests and offline re-indexing checks
    where no local Ollama server is running. Do not use as a semantic model in
    production deployments.
    """

    def __init__(self, dimension: int = 64, *, ngram_size: int = 3) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if ngram_size <= 0:
            raise ValueError("ngram_size must be positive")
        self._dimension = dimension
        self._ngram_size = ngram_size

    @property
    def model_name(self) -> str:
        return f"deterministic-hash-{self._dimension}d"

    def embed(self, text: str) -> list[float]:
        cleaned = " ".join(text.lower().split())
        if not cleaned:
            return [0.0] * self._dimension
        padded = f" {cleaned} "
        buckets = [0.0] * self._dimension
        if len(padded) < self._ngram_size:
            ngrams = [padded]
        else:
            ngrams = [
                padded[i : i + self._ngram_size]
                for i in range(len(padded) - self._ngram_size + 1)
            ]
        for gram in ngrams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            buckets[idx] += sign
        return _l2_normalize(buckets)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class LocalOnnxEmbeddingAdapter:
    """Zero-server local CPU semantic embedding adapter using ONNX MiniLM-L6-v2.

    Reuses ChromaDB's built-in ``ONNXMiniLM_L6_V2`` runtime (no Ollama daemon,
    no API keys, and no extra pip packages required). The ~79 MB ONNX model is
    loaded lazily on first ``embed()`` call and cached locally by ChromaDB.

    Note:
        ``all-MiniLM-L6-v2`` has a much lower background cosine noise floor than
        models like ``nomic-embed-text``. Use ``recommended_tau_0`` (``0.15``) as
        a starting point or run ``calibrate_from_log`` on your domain traffic.
    """

    recommended_tau_0: float = 0.15

    def __init__(self, *, normalize: bool = True) -> None:
        self._normalize = normalize
        self._fn: Any | None = None

    @property
    def model_name(self) -> str:
        return "onnx-all-MiniLM-L6-v2"

    def _load(self) -> Any:
        if self._fn is None:
            try:
                import importlib

                ef_mod = importlib.import_module("chromadb.utils.embedding_functions")
                onnx_cls = getattr(ef_mod, "ONNXMiniLM_L6_V2")
                self._fn = onnx_cls()
            except Exception as exc:
                raise EmbeddingError(
                    "Unable to initialize local ONNXMiniLM_L6_V2 embedding model. "
                    "Ensure chromadb and onnxruntime are installed."
                ) from exc
        return self._fn

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        fn = self._load()
        try:
            raw_vectors = fn(list(texts))
        except Exception as exc:
            raise EmbeddingError(f"Local ONNX embedding failed: {exc}") from exc

        result: list[list[float]] = []
        for raw in raw_vectors:
            tolist_fn = getattr(raw, "tolist", None)
            vec_raw = tolist_fn() if callable(tolist_fn) else list(raw)
            vec = [float(x) for x in vec_raw]
            result.append(_l2_normalize(vec) if self._normalize else vec)
        return result

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

