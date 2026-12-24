"""Append-only run registry.

The registry is a single JSONL file: one line per run, written once when the run
finishes. That choice is deliberate.

* A human can open it with ``less`` or ``grep`` and read every run.
* Appending is crash-safe enough to matter: the file is opened in append mode and
  each record is written with a single ``write`` followed by ``fsync``. A process
  killed mid-write can leave at most one torn trailing line, and the reader drops
  it with a warning instead of failing the whole sweep.
* Nothing is ever rewritten in place, so a corrupted record cannot damage the
  runs around it, and no lock file is needed for the single-writer case.
"""

from __future__ import annotations

import json
import os
import socket
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

STATUSES = ("ok", "failed", "pruned")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RunRecord:
    run_id: str
    fingerprint: str
    sweep_id: str
    config: dict[str, Any]
    status: str
    metrics: dict[str, float] = field(default_factory=dict)
    started_at: str = ""
    ended_at: str = ""
    duration_s: float = 0.0
    seed: int = 0
    budget: float = 1.0
    host: str = ""
    error: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_line(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False) + "\n"


class Registry:
    def __init__(self, path: str | Path, warn: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.warn = warn
        self._cache: dict[str, RunRecord] | None = None

    # -- writing -----------------------------------------------------------
    def append(self, record: RunRecord) -> None:
        line = record.to_line()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        if self._cache is not None:
            self._cache[record.fingerprint] = record

    # -- reading -----------------------------------------------------------
    def load(self, refresh: bool = False) -> dict[str, RunRecord]:
        """Every readable record, keyed by fingerprint. The last write wins."""
        if self._cache is not None and not refresh:
            return self._cache
        records: dict[str, RunRecord] = {}
        torn = 0
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as fh:
                for raw in fh:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        body = json.loads(raw)
                        record = RunRecord(**body)
                    except (json.JSONDecodeError, TypeError):
                        torn += 1
                        continue
                    records[record.fingerprint] = record
        if torn and self.warn:
            print(f"[registry] skipped {torn} unreadable record(s) in {self.path}")
        self._cache = records
        return records

    def all(self) -> list[RunRecord]:
        return sorted(self.load().values(), key=lambda r: (r.ended_at or "", r.run_id))

    def done_fingerprints(self, statuses: Iterable[str] = ("ok", "pruned")) -> set[str]:
        wanted = set(statuses)
        return {fp for fp, rec in self.load().items() if rec.status in wanted}

    def by_fingerprint(self, fp: str) -> RunRecord | None:
        return self.load().get(fp)

    def count_by_status(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rec in self.load().values():
            counts[rec.status] = counts.get(rec.status, 0) + 1
        return counts


def hostname() -> str:
    try:
        return socket.gethostname()
    except OSError:  # pragma: no cover - defensive
        return "unknown"
