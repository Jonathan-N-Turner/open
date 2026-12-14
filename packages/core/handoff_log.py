"""Append-only immutable JSONL audit log serving as the single source of truth."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path

from core.schemas import AntidoteRecord, EventType, HandoffEvent, ScarRecord


def _compute_event_hash(event: HandoffEvent, prev_hash: str | None) -> str:
    """Compute a deterministic SHA-256 digest over the canonical event payload."""
    payload = event.model_dump(mode="json", exclude={"prev_hash", "event_hash"})
    canonical = json.dumps(
        {"prev_hash": prev_hash, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class HandoffLog:
    """Append-only JSONL log with SHA-256 hash chaining and state replay.

    All vector indexes (such as ChromaDB collections) are treated as disposable
    derived caches. This JSONL log is the authoritative ledger from which all
    scars, antidotes, routing telemetry, and overrides can be reconstructed.
    """

    def __init__(self, path: str | Path, *, fsync: bool = False) -> None:
        self._path = Path(path)
        self._fsync = fsync

    @property
    def path(self) -> Path:
        """Filesystem path to the JSONL audit file."""
        return self._path

    def _last_hash(self) -> str | None:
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

    def append(self, event: HandoffEvent) -> HandoffEvent:
        """Seal and append a single immutable event to the JSONL log."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        prev_hash = self._last_hash()
        event_hash = _compute_event_hash(event, prev_hash)
        sealed = event.model_copy(update={"prev_hash": prev_hash, "event_hash": event_hash})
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

    def replay_state(
        self,
        *,
        namespace: str | None = None,
    ) -> tuple[dict[str, ScarRecord], dict[str, AntidoteRecord]]:
        """Reconstruct authoritative scars and antidotes by replaying the log."""
        scars: dict[str, ScarRecord] = {}
        antidotes: dict[str, AntidoteRecord] = {}
        for event in self.iter_events(namespace=namespace):
            if event.event_type == "scar_recorded" and event.scar is not None:
                scars[event.scar.scar_id] = event.scar
            elif event.event_type == "antidote_recorded" and event.antidote is not None:
                antidotes[event.antidote.antidote_id] = event.antidote
        return scars, antidotes

    def verify_integrity(self) -> bool:
        """Verify that every event's hash matches its content and predecessor."""
        expected_prev: str | None = None
        for event in self.iter_events():
            if event.prev_hash != expected_prev:
                return False
            expected_hash = _compute_event_hash(event, expected_prev)
            if event.event_hash != expected_hash:
                return False
            expected_prev = event.event_hash
        return True
