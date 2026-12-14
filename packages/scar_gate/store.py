"""ChromaDB derived cache (knowledge_live, scars_prior) with zero-amnesia JSONL re-indexing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from core.embeddings import EmbeddingProvider
from core.handoff_log import HandoffLog
from core.schemas import AntidoteRecord, ScarRecord
from scar_gate.math_core import cosine_similarity

KNOWLEDGE_LIVE_COLLECTION = "knowledge_live"
SCARS_PRIOR_COLLECTION = "scars_prior"


@dataclass(frozen=True)
class ReindexStats:
    """Counters returned after rebuilding derived ChromaDB collections from JSONL."""

    scars_indexed: int
    antidotes_indexed: int
    embeddings_computed: int


def _clear_chroma_cache() -> None:
    """Safely evict ChromaDB's process-wide SharedSystemClient registry if available."""
    try:
        import importlib

        client_mod = importlib.import_module("chromadb.api.client")
        shared_cls = getattr(client_mod, "SharedSystemClient", None)
        clear_fn = getattr(shared_cls, "clear_system_cache", None)
        if callable(clear_fn):
            clear_fn()
    except Exception:
        pass


class DerivedVectorStore:
    """Disposable ChromaDB projection backed by two isolated collections.

    - ``knowledge_live``: Verified mitigations (:class:`AntidoteRecord`) and live knowledge.
    - ``scars_prior``: Negative-space failure boundaries (:class:`ScarRecord`).

    The vector index is strictly a derived cache. Deleting or wiping it causes
    zero amnesia because :meth:`reindex_from_handoff_log` rebuilds both
    collections deterministically from the append-only :class:`HandoffLog`.
    """

    def __init__(
        self,
        client: Any | None = None,
        *,
        sync_state_path: str | Path | None = None,
    ) -> None:
        self._client: Any = client if client is not None else chromadb.EphemeralClient()
        self._sync_state_path: Path | None = (
            Path(sync_state_path) if sync_state_path is not None else None
        )
        self._ensure_collections()

    @classmethod
    def from_path(cls, path: str | Path) -> DerivedVectorStore:
        """Create a persistent derived ChromaDB cache stored under ``path``."""
        resolved = Path(path)
        sqlite_file = resolved / "chroma.sqlite3"
        if not sqlite_file.exists():
            # Avoid reusing a stale in-process Rust/SQLite handle after cache deletion.
            _clear_chroma_cache()
        resolved.mkdir(parents=True, exist_ok=True)
        return cls(
            client=chromadb.PersistentClient(path=str(resolved)),
            sync_state_path=resolved / ".sync_state.json",
        )

    def read_sync_state(self) -> tuple[int, str | None] | None:
        """Read the ``(event_count, head_hash)`` last synced from ``HandoffLog``."""
        if self._sync_state_path is None or not self._sync_state_path.exists():
            return None
        try:
            import json

            data = json.loads(self._sync_state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            count = int(data["event_count"])
            head_hash = data.get("head_hash")
            return count, (str(head_hash) if head_hash is not None else None)
        except Exception:
            return None

    def write_sync_state(self, event_count: int, head_hash: str | None) -> None:
        """Persist the latest ``(event_count, head_hash)`` synced to this cache."""
        if self._sync_state_path is None:
            return
        import json

        self._sync_state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._sync_state_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps({"event_count": event_count, "head_hash": head_hash}),
            encoding="utf-8",
        )
        tmp_path.replace(self._sync_state_path)

    def delete_scar(self, scar_id: str) -> None:
        """Remove a retired scar from ``scars_prior``."""
        try:
            self._scars_prior.delete(ids=[scar_id])
        except Exception:
            pass

    def delete_antidote(self, antidote_id: str) -> None:
        """Remove a retired antidote from ``knowledge_live``."""
        try:
            self._knowledge_live.delete(ids=[antidote_id])
        except Exception:
            pass

    def close(self) -> None:
        """Close the underlying ChromaDB client handle when supported."""
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()

    def _ensure_collections(self) -> None:
        self._knowledge_live = self._client.get_or_create_collection(
            name=KNOWLEDGE_LIVE_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._scars_prior = self._client.get_or_create_collection(
            name=SCARS_PRIOR_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def knowledge_live_count(self) -> int:
        """Number of records currently stored in ``knowledge_live``."""
        return int(self._knowledge_live.count())

    @property
    def scars_prior_count(self) -> int:
        """Number of records currently stored in ``scars_prior``."""
        return int(self._scars_prior.count())

    def upsert_scar(self, scar: ScarRecord) -> None:
        """Upsert a negative-space :class:`ScarRecord` into ``scars_prior``."""
        if scar.embedding is None or not scar.embedding:
            raise ValueError(f"ScarRecord '{scar.scar_id}' requires a non-empty embedding")
        self._scars_prior.upsert(
            ids=[scar.scar_id],
            embeddings=[list(scar.embedding)],
            documents=[f"{scar.summary}\n{scar.failure_mode}"],
            metadatas=[
                {
                    "namespace": scar.namespace,
                    "bucket": scar.bucket,
                    "severity": float(scar.severity),
                    "authority": scar.authority.value,
                    "logical_step": int(scar.logical_step),
                    "payload_json": scar.model_dump_json(),
                }
            ],
        )

    def upsert_antidote(self, antidote: AntidoteRecord) -> None:
        """Upsert an :class:`AntidoteRecord` into ``knowledge_live``."""
        if antidote.embedding is None or not antidote.embedding:
            raise ValueError(
                f"AntidoteRecord '{antidote.antidote_id}' requires a non-empty embedding"
            )
        self._knowledge_live.upsert(
            ids=[antidote.antidote_id],
            embeddings=[list(antidote.embedding)],
            documents=[f"{antidote.summary}\n{antidote.mitigation}"],
            metadatas=[
                {
                    "record_type": "antidote",
                    "namespace": antidote.namespace,
                    "bucket": antidote.bucket,
                    "authority": antidote.authority.value,
                    "target_scar_id": antidote.target_scar_id or "",
                    "verified": bool(antidote.verified),
                    "confidence": float(antidote.confidence),
                    "logical_step": int(antidote.logical_step),
                    "payload_json": antidote.model_dump_json(),
                }
            ],
        )

    def upsert_knowledge(
        self,
        doc_id: str,
        text: str,
        embedding: list[float],
        *,
        namespace: str = "default",
        bucket: str = "general",
    ) -> None:
        """Upsert a positive live-knowledge document into ``knowledge_live``."""
        if not embedding:
            raise ValueError(f"Knowledge document '{doc_id}' requires a non-empty embedding")
        self._knowledge_live.upsert(
            ids=[doc_id],
            embeddings=[list(embedding)],
            documents=[text],
            metadatas=[
                {
                    "record_type": "knowledge",
                    "namespace": namespace,
                    "bucket": bucket,
                }
            ],
        )

    @staticmethod
    def _build_where(
        *,
        namespace: str,
        bucket: str | None = None,
        record_type: str | None = None,
    ) -> dict[str, Any]:
        clauses: list[dict[str, Any]] = [{"namespace": namespace}]
        if bucket is not None:
            clauses.append({"bucket": bucket})
        if record_type is not None:
            clauses.append({"record_type": record_type})
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def query_scars(
        self,
        embedding: list[float],
        *,
        namespace: str = "default",
        bucket: str | None = None,
        top_k: int = 25,
    ) -> list[tuple[ScarRecord, float]]:
        """Query ``scars_prior`` with strict namespace/bucket partition filtering."""
        total = self.scars_prior_count
        if total == 0:
            return []
        where = self._build_where(namespace=namespace, bucket=bucket)
        # Count matching partition size safely by capping n_results to total.
        n_results = min(top_k, total)
        raw = self._scars_prior.query(
            query_embeddings=[list(embedding)],
            n_results=n_results,
            where=where,
            include=["metadatas", "embeddings"],
        )
        metadatas = (raw.get("metadatas") or [[]])[0]
        embeddings = (raw.get("embeddings") or [[]])[0]
        results: list[tuple[ScarRecord, float]] = []
        for idx, meta in enumerate(metadatas):
            if not meta or "payload_json" not in meta:
                continue
            scar = ScarRecord.model_validate_json(str(meta["payload_json"]))
            vec = scar.embedding
            if vec is None and idx < len(embeddings) and embeddings[idx] is not None:
                vec = [float(x) for x in embeddings[idx]]
            sim = cosine_similarity(embedding, vec) if vec is not None else 0.0
            results.append((scar, sim))
        return results

    def query_antidotes(
        self,
        embedding: list[float],
        *,
        namespace: str = "default",
        bucket: str | None = None,
        top_k: int = 25,
    ) -> list[tuple[AntidoteRecord, float]]:
        """Query verified/unverified antidotes in ``knowledge_live`` within a partition."""
        total = self.knowledge_live_count
        if total == 0:
            return []
        where = self._build_where(namespace=namespace, bucket=bucket, record_type="antidote")
        n_results = min(top_k, total)
        raw = self._knowledge_live.query(
            query_embeddings=[list(embedding)],
            n_results=n_results,
            where=where,
            include=["metadatas", "embeddings"],
        )
        metadatas = (raw.get("metadatas") or [[]])[0]
        embeddings = (raw.get("embeddings") or [[]])[0]
        results: list[tuple[AntidoteRecord, float]] = []
        for idx, meta in enumerate(metadatas):
            if not meta or "payload_json" not in meta:
                continue
            antidote = AntidoteRecord.model_validate_json(str(meta["payload_json"]))
            vec = antidote.embedding
            if vec is None and idx < len(embeddings) and embeddings[idx] is not None:
                vec = [float(x) for x in embeddings[idx]]
            sim = cosine_similarity(embedding, vec) if vec is not None else 0.0
            results.append((antidote, sim))
        return results

    def wipe(self) -> None:
        """Delete and recreate both derived ChromaDB collections."""
        for name in (KNOWLEDGE_LIVE_COLLECTION, SCARS_PRIOR_COLLECTION):
            try:
                self._client.delete_collection(name=name)
            except Exception:
                pass
        if self._sync_state_path is not None and self._sync_state_path.exists():
            try:
                self._sync_state_path.unlink()
            except OSError:
                pass
        self._ensure_collections()

    def reindex_from_handoff_log(
        self,
        log: HandoffLog,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        namespace: str | None = None,
        wipe_first: bool = True,
    ) -> ReindexStats:
        """Deterministically rebuild ``scars_prior`` and ``knowledge_live`` from JSONL."""
        if wipe_first:
            self.wipe()

        scars, antidotes = log.replay_state(namespace=namespace)
        computed = 0

        for scar in scars.values():
            target = scar
            if target.embedding is None:
                if embedding_provider is None:
                    raise ValueError(
                        f"Scar '{target.scar_id}' has no stored embedding and no "
                        "embedding_provider was supplied for re-indexing."
                    )
                vec = embedding_provider.embed(f"{target.summary}\n{target.failure_mode}")
                target = target.model_copy(update={"embedding": vec})
                computed += 1
            self.upsert_scar(target)

        for antidote in antidotes.values():
            target_anti = antidote
            if target_anti.embedding is None:
                if embedding_provider is None:
                    raise ValueError(
                        f"Antidote '{target_anti.antidote_id}' has no stored embedding and no "
                        "embedding_provider was supplied for re-indexing."
                    )
                vec = embedding_provider.embed(f"{target_anti.summary}\n{target_anti.mitigation}")
                target_anti = target_anti.model_copy(update={"embedding": vec})
                computed += 1
            self.upsert_antidote(target_anti)

        if namespace is None:
            event_count, head_hash = log.head_state()
            self.write_sync_state(event_count, head_hash)

        return ReindexStats(
            scars_indexed=len(scars),
            antidotes_indexed=len(antidotes),
            embeddings_computed=computed,
        )
