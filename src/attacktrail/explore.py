"""First look at raw CDM logs: what's in them, how much, over what time span.

Works straight on the raw files (no graph needed), streaming, so it's safe to run on
the full multi-GB dataset; use `limit` for a quick peek at the first N records.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from .cdm import _props, iter_records


@dataclass
class LogSummary:
    records: int = 0
    kinds: Counter = field(default_factory=Counter)  # Event, Subject, FileObject, ...
    events: Counter = field(default_factory=Counter)  # EVENT_READ, EVENT_WRITE, ...
    busiest: Counter = field(default_factory=Counter)  # process name -> events performed
    first_ts: int | None = None
    last_ts: int | None = None

    def add(self, kind: str, body: dict) -> None:
        self.records += 1
        self.kinds[kind] += 1
        if kind != "Event":
            return
        self.events[body.get("type", "?")] += 1
        name = _props(body).get("exec")
        if name:
            self.busiest[name] += 1
        ts = int(body.get("timestampNanos") or 0)
        if ts > 0:  # some records carry 0 / missing timestamps
            self.first_ts = ts if self.first_ts is None else min(self.first_ts, ts)
            self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)

    def report(self, top: int = 15) -> str:
        def when(ns: int | None) -> str:
            if ns is None:
                return "?"
            return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        lines = [f"{self.records:,} records, {when(self.first_ts)} -> {when(self.last_ts)}", ""]
        lines.append("Record kinds:")
        lines += [f"  {n:>14,}  {k}" for k, n in self.kinds.most_common()]
        lines.append(f"\nTop {top} event types:")
        lines += [f"  {n:>14,}  {k}" for k, n in self.events.most_common(top)]
        lines.append(f"\nTop {top} busiest processes:")
        lines += [f"  {n:>14,}  {k}" for k, n in self.busiest.most_common(top)]
        return "\n".join(lines)


def summarize(paths: Iterable[str | Path], limit: int | None = None) -> LogSummary:
    summary = LogSummary()
    for kind, body in islice(iter_records(paths), limit):
        summary.add(kind, body)
    return summary


def sample(paths: Iterable[str | Path], kind: str, n: int = 3) -> list[dict]:
    """The first n raw records of one kind, to eyeball the real field layout."""
    found = (body for k, body in iter_records(paths) if k == kind)
    return list(islice(found, n))
