"""Append-only immutable JSONL audit log serving as the single source of truth.

Hardening guarantees:
- Exclusive cross-thread and cross-process file locking on appends and recovery.
- Durable ``fsync=True`` default.
- Optional HMAC-SHA256 keyed chaining + external head-hash / min-count anchors
  to detect full-file rewrites and truncation.
- First-write-wins ID immutability with authority-gated retirement tombstones
  (re-recording an existing ``scar_id`` cannot silently downgrade its severity).
- Safe recovery of a truncated trailing line after an abrupt mid-write crash.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from core.schemas import AntidoteRecord, EventType, HandoffEvent, ScarRecord

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None  # type: ignore[assignment]

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def _get_thread_lock(resolved_path: Path) -> threading.Lock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved_path)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[resolved_path] = lock
        return lock


def _compute_event_hash(
    event: HandoffEvent,
    prev_hash: str | None,
    *,
    hmac_key: bytes | None = None,
) -> str:
    """Compute a deterministic SHA-256 or HMAC-SHA256 digest over the canonical payload."""
    payload = event.model_dump(mode="json", exclude={"prev_hash", "event_hash"})
    canonical = json.dumps(
        {"prev_hash": prev_hash, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    if hmac_key is not None:
        return hmac.new(hmac_key, canonical, hashlib.sha256).hexdigest()
    return hashlib.sha256(canonical).hexdigest()


class HandoffLog:
    """Append-only JSONL log with file locking, hash/HMAC chaining, and state replay.

    All vector indexes (such as ChromaDB collections) are treated as disposable
    derived caches. This JSONL log is the authoritative ledger from which all
    scars, antidotes, routing telemetry, and overrides can be reconstructed.

    Integrity model:
    - Without ``hmac_key``: SHA-256 chaining detects accidental corruption and
      in-place line edits, but cannot prevent a writer with file permissions from
      rewriting the entire file from scratch.
    - With ``hmac_key`` (held outside agent/writer reach) and external anchoring
      of ``head_state()`` via ``verify_integrity(expected_head_hash=..., min_event_count=...)``:
      detects full-file rewrites, silent truncation, and file deletion.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        fsync: bool = True,
        hmac_key: bytes | None = None,
    ) -> None:
        self._path = Path(path)
        self._resolved = self._path.resolve()
        self._lock_path = Path(f"{self._path}.lock")
        self._fsync = fsync
        self._hmac_key = hmac_key

    @property
    def path(self) -> Path:
        """Filesystem path to the JSONL audit file."""
        return self._path

    @contextlib.contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        """Acquire both an in-process thread lock and an OS-level advisory file lock."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        thread_lock = _get_thread_lock(self._resolved)
        with thread_lock:
            lock_handle: Any | None = None
            try:
                if _fcntl is not None:
                    lock_handle = self._lock_path.open("a+", encoding="utf-8")
                    _fcntl.flock(lock_handle.fileno(), _fcntl.LOCK_EX)
                yield
            finally:
                if lock_handle is not None:
                    try:
                        if _fcntl is not None:
                            _fcntl.flock(lock_handle.fileno(), _fcntl.LOCK_UN)
                    finally:
                        lock_handle.close()

    def _read_last_hash_unlocked(self) -> str | None:
        if not self._path.exists() or self._path.stat().st_size == 0:
            return None
        last_line: str | None = None
        with self._path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if last_line is None:
            return None
        event = HandoffEvent.model_validate_json(last_line)
        return event.event_hash

    def recover_partial_tail(self) -> bool:
        """Recover from an abrupt crash that left a truncated trailing JSONL line.

        Inspects only the final non-empty line under the exclusive lock. If that
        final line fails JSON/schema validation, truncates it cleanly and returns
        ``True``. Corrupt middle lines are never silently discarded.
        """
        with self._exclusive_lock():
            if not self._path.exists() or self._path.stat().st_size == 0:
                return False
            raw_bytes = self._path.read_bytes()
            lines = raw_bytes.splitlines(keepends=True)
            if not lines:
                return False

            # Locate the last non-whitespace line.
            last_idx = len(lines) - 1
            while last_idx >= 0 and not lines[last_idx].strip():
                last_idx -= 1
            if last_idx < 0:
                return False

            candidate = lines[last_idx].strip()
            try:
                HandoffEvent.model_validate_json(candidate.decode("utf-8"))
                return False
            except (UnicodeDecodeError, ValueError, ValidationError):
                truncated_bytes = b"".join(lines[:last_idx])
                with self._path.open("wb") as handle:
                    handle.write(truncated_bytes)
                    handle.flush()
                    if self._fsync:
                        os.fsync(handle.fileno())
                return True

    def append(self, event: HandoffEvent) -> HandoffEvent:
        """Seal and append a single immutable event under an exclusive file lock."""
        with self._exclusive_lock():
            prev_hash = self._read_last_hash_unlocked()
            event_hash = _compute_event_hash(event, prev_hash, hmac_key=self._hmac_key)
            sealed = event.model_copy(
                update={"prev_hash": prev_hash, "event_hash": event_hash}
            )
            serialized = sealed.model_dump_json()

            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(serialized + "\n")
                handle.flush()
                if self._fsync:
                    os.fsync(handle.fileno())
            return sealed

    def iter_events(
        self,
        *,
        event_type: EventType | None = None,
        namespace: str | None = None,
    ) -> Iterator[HandoffEvent]:
        """Stream events from disk in chronological append order."""
        if not self._path.exists():
            return
        with self._path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                event = HandoffEvent.model_validate_json(stripped)
                if event_type is not None and event.event_type != event_type:
                    continue
                if namespace is not None and event.namespace != namespace:
                    continue
                yield event

    def read_all(
        self,
        *,
        event_type: EventType | None = None,
        namespace: str | None = None,
    ) -> list[HandoffEvent]:
        """Materialize all matching events from the audit log."""
        return list(self.iter_events(event_type=event_type, namespace=namespace))

    def head_state(self) -> tuple[int, str | None]:
        """Return ``(event_count, last_event_hash)`` for cache sync and anchoring."""
        count = 0
        last_hash: str | None = None
        for event in self.iter_events():
            count += 1
            last_hash = event.event_hash
        return count, last_hash

    def replay_state(
        self,
        *,
        namespace: str | None = None,
    ) -> tuple[dict[str, ScarRecord], dict[str, AntidoteRecord]]:
        """Reconstruct authoritative scars and antidotes by replaying the log.

        Enforces immutable IDs (first-write-wins) so re-recording an existing
        ``scar_id`` at lower severity cannot overwrite an active boundary. Records
        may only be removed by explicit ``scar_retired`` / ``antidote_retired``
        tombstone events carrying authority rank >= the target record's rank.
        """
        scars: dict[str, ScarRecord] = {}
        antidotes: dict[str, AntidoteRecord] = {}
        retired_scars: set[str] = set()
        retired_antidotes: set[str] = set()

        for event in self.iter_events(namespace=namespace):
            if event.event_type == "scar_recorded" and event.scar is not None:
                sid = event.scar.scar_id
                if sid not in scars and sid not in retired_scars:
                    scars[sid] = event.scar
            elif event.event_type == "scar_retired" and event.target_id is not None:
                existing_scar = scars.get(event.target_id)
                if (
                    existing_scar is not None
                    and event.retirement_authority is not None
                    and event.retirement_authority.rank >= existing_scar.authority.rank
                ):
                    del scars[event.target_id]
                    retired_scars.add(event.target_id)
            elif event.event_type == "antidote_recorded" and event.antidote is not None:
                aid = event.antidote.antidote_id
                if aid not in antidotes and aid not in retired_antidotes:
                    antidotes[aid] = event.antidote
            elif event.event_type == "antidote_retired" and event.target_id is not None:
                existing_anti = antidotes.get(event.target_id)
                if (
                    existing_anti is not None
                    and event.retirement_authority is not None
                    and event.retirement_authority.rank >= existing_anti.authority.rank
                ):
                    del antidotes[event.target_id]
                    retired_antidotes.add(event.target_id)

        return scars, antidotes

    def verify_integrity(
        self,
        *,
        expected_head_hash: str | None = None,
        min_event_count: int | None = None,
    ) -> bool:
        """Verify hash/HMAC chain integrity, optional head anchor, and minimum length.

        Returns ``False`` on any malformed JSON line, broken chain link, invalid
        HMAC signature, unexpected truncation (``count < min_event_count``), or
        mismatch against an externally anchored ``expected_head_hash``.
        """
        expected_prev: str | None = None
        count = 0
        try:
            for event in self.iter_events():
                if event.prev_hash != expected_prev:
                    return False
                expected_hash = _compute_event_hash(
                    event, expected_prev, hmac_key=self._hmac_key
                )
                if event.event_hash is None or not hmac.compare_digest(
                    event.event_hash, expected_hash
                ):
                    return False
                expected_prev = event.event_hash
                count += 1
        except (UnicodeDecodeError, ValueError, ValidationError):
            return False

        if min_event_count is not None and count < min_event_count:
            return False
        if expected_head_hash is not None:
            if expected_prev is None or not hmac.compare_digest(
                expected_prev, expected_head_hash
            ):
                return False
        return True
