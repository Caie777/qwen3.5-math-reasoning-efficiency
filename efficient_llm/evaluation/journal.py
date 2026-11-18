"""Crash-safe per-sample journal for long CPU evaluation runs.

A 4B run over the Full tier issues 3291 sequential generations on a CPU-only
machine: hours of work. Without incremental persistence a single crash, OOM or
reboot loses everything. This journal appends one JSON line per completed sample
and lets a restarted run reuse those lines instead of regenerating them.

Design rules
------------
* **Append-only.** Each sample is one line, flushed and fsync'd immediately, so a
  killed process loses at most the in-flight sample.
* **Identity-checked.** A line is only reused when its ``sample_id`` AND rendered
  ``prompt`` match the current run; a changed prompt (different template, budget
  or protocol) is a different measurement and is regenerated.
* **Never silently mixed.** The journal records the run identity it belongs to;
  loading it with a different identity is refused rather than mis-attributed.
* **Resumable from a prefix.** A torn final line (crash mid-write) is discarded,
  not treated as data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

JOURNAL_SCHEMA_VERSION = 1


class JournalError(RuntimeError):
    """The journal cannot be used for this run (wrong identity or corruption)."""


class SampleJournal:
    """Append-only record of completed samples for one (run, dataset) pair."""

    def __init__(self, path, identity: Optional[Mapping[str, Any]] = None):
        self.path = Path(path)
        self.identity = dict(identity or {})
        self._index: dict[str, dict] = {}
        self._handle = None
        self._loaded = False
        self._truncate_at = None

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def load(self) -> "SampleJournal":
        """Read existing entries, discarding a torn trailing line."""
        self._index.clear()
        self._truncate_at = None
        self._loaded = False
        if not self.path.is_file():
            self._loaded = True
            return self
        found_header = False
        with self.path.open("rb") as handle:
            for index, line in enumerate(handle, 1):
                if not line.endswith(b"\n"):
                    # A writer did not finish the last commit. Remember its
                    # byte offset, so a later append replaces the torn suffix.
                    self._truncate_at = handle.tell() - len(line)
                    break
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise JournalError(f"{self.path}: corrupt line {index}") from exc
                if not isinstance(entry, dict):
                    raise JournalError(f"{self.path}: line {index} is not an object")
                if "__run_identity__" in entry:
                    if found_header or self._index:
                        raise JournalError(f"{self.path}: unexpected run identity header on line {index}")
                    if self.identity and entry["__run_identity__"] != self.identity:
                        raise JournalError(f"{self.path}: journal belongs to a different run; use a different --resume path")
                    found_header = True
                    continue
                if self.identity and not found_header:
                    raise JournalError(f"{self.path}: journal is missing its run identity header; use a different --resume path")
                if "sample_id" not in entry:
                    raise JournalError(f"{self.path}: line {index} has no sample_id")
                self._index[str(entry["sample_id"])] = entry
        if self.identity and not found_header:
            # Only blanks and/or a torn header remain; a first append must
            # initialize a new header, just as for an empty file.
            self._truncate_at = 0
        self._loaded = True
        return self

    # ------------------------------------------------------------------ #
    # Access
    # ------------------------------------------------------------------ #
    def get(self, sample_id: str) -> Optional[dict]:
        if not self._loaded:
            self.load()
        return self._index.get(str(sample_id))

    def __len__(self) -> int:
        if not self._loaded:
            self.load()
        return len(self._index)

    def __contains__(self, sample_id) -> bool:
        return self.get(str(sample_id)) is not None

    @property
    def completed_ids(self) -> tuple:
        if not self._loaded:
            self.load()
        return tuple(self._index)

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #
    def _open(self):
        if self._handle is not None:
            return self._handle
        if not self._loaded:
            self.load()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._truncate_at is not None:
            with self.path.open("r+b") as handle:
                handle.truncate(self._truncate_at)
            self._truncate_at = None
        fresh = not self.path.exists() or self.path.stat().st_size == 0
        self._handle = self.path.open("a", encoding="utf-8")
        if fresh and self.identity:
            self._handle.write(json.dumps({"__run_identity__": self.identity},
                                          ensure_ascii=False, sort_keys=True) + "\n")
            self._flush()
        return self._handle

    def _flush(self):
        # fsync so a hard kill cannot lose the line that was just written.
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def append(self, record: Mapping[str, Any]) -> None:
        """Persist one completed sample. Idempotent per sample_id."""
        if not isinstance(record, Mapping) or "sample_id" not in record:
            raise JournalError("journal entries need a sample_id")
        payload = {key: value for key, value in record.items() if not key.startswith("__")}
        handle = self._open()
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        self._flush()
        self._index[str(payload["sample_id"])] = payload

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def journal_for(directory, run_identity: Mapping[str, Any], dataset: str,
                split: str) -> SampleJournal:
    """A journal path derived from the run identity, dataset and split."""
    base = Path(directory)
    name = f"{dataset}-{split}.jsonl"
    return SampleJournal(base / name, identity=dict(run_identity)).load()
