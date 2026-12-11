"""Ground-truth labels: which graph nodes belong to an attack.

Built from indicators of compromise (attacker IPs and dropped files) transcribed from
DARPA's ground-truth report (see labels/*.toml), in two steps:

1. seeds:    network-flow nodes whose remote IP is an attacker IP, and file nodes whose
             path (or, when the report gives no directory, base name) is a dropped file;
2. expand:   processes that touched a seed during that attack's time window, i.e. the
             programs that talked to the attacker or wrote/ran the dropped files.

These labels are only ever used for scoring. The detector never sees them.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .cdm import NODE_FILE, NODE_NETFLOW, NODE_PROCESS


@dataclass
class Attack:
    name: str
    start_ns: int
    end_ns: int
    ips: set[str] = field(default_factory=set)
    files: set[str] = field(default_factory=set)


def _ns(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp() * 1e9)  # 3.11+ parses a trailing "Z"


def load_attacks(path: str | Path) -> list[Attack]:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    return [
        Attack(a["name"], _ns(a["start"]), _ns(a["end"]), set(a.get("ips", [])),
               set(a.get("files", [])))
        for a in raw["attack"]
    ]


def _remote_ip(label: str) -> str:
    remote = label.split("->")[-1].strip()
    return remote.rsplit(":", 1)[0]


def _file_matches(path: str, files: set[str]) -> bool:
    if not path:
        return False
    if path in files:
        return True
    base = path.rsplit("/", 1)[-1]
    return any("/" not in f and f == base for f in files)


def label_nodes(nodes: pd.DataFrame, edges: dict, attacks: list[Attack]) -> pd.DataFrame:
    """Return one row per malicious node: idx, kind, label, attack, reason."""
    kinds = nodes["kind"].to_numpy()
    labels = nodes["label"].to_numpy()
    rows: dict[int, tuple[str, str]] = {}

    src, dst = edges["src"], edges["dst"]
    for a in attacks:
        in_window = (edges["ts"] >= a.start_ns) & (edges["ts"] <= a.end_ns)
        # only nodes active during the attack can be its seeds: the same file name can
        # belong to unrelated benign activity on other days
        active = np.zeros(len(nodes), dtype=bool)
        active[src[in_window]] = True
        active[dst[in_window]] = True
        seeds = [
            i for i in np.flatnonzero(active)
            if (kinds[i] == NODE_NETFLOW and _remote_ip(labels[i]) in a.ips)
            or (kinds[i] == NODE_FILE and _file_matches(labels[i], a.files))
        ]
        for i in seeds:
            rows.setdefault(int(i), (a.name, "matches indicator"))
        if not seeds:
            continue

        seed_mask = np.zeros(len(nodes), dtype=bool)
        seed_mask[seeds] = True
        touched = in_window & (seed_mask[src] | seed_mask[dst])
        for other in np.unique(np.concatenate([src[touched], dst[touched]])):
            if kinds[other] == NODE_PROCESS:
                rows.setdefault(int(other), (a.name, "touched an indicator during the attack"))

    out = pd.DataFrame(
        [(i, kinds[i], labels[i], name, why) for i, (name, why) in sorted(rows.items())],
        columns=["idx", "kind", "label", "attack", "reason"],
    )
    return out
