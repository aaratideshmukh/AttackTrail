"""Rarity baseline: the simple, no-deep-learning detector the GNN has to beat.

Idea: every edge is a *behaviour* of some process, e.g.
    ("nginx", EVENT_WRITE, "file:/var/log/nginx/access.log")
Learn from a clean training period how often each process shows each behaviour.
Later, an edge is suspicious if that process almost never did that before:

    rarity = -log( (count(process, behaviour) + 1) / (total(process) + V) )

where V is the number of distinct behaviours seen in training (add-one smoothing,
so never-seen behaviours get a large but finite score). A node's score is the mean
of its top-k most surprising edges, so one odd action stands out but a single noisy
edge doesn't dominate a node that's otherwise busy and normal.

Objects are generalised before counting, so /tmp/tmp8f3a1 and /tmp/tmp77c02 count as
the same behaviour, and network flows count by remote address, not by random port.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .cdm import INBOUND_EVENTS, NODE_FILE, NODE_NETFLOW, NODE_PROCESS

_NUMBERY = re.compile(r"[0-9a-f]*[0-9][0-9a-f]*", re.IGNORECASE)


def generalize(kind: str, label: str) -> str:
    """Collapse a node into the 'thing' a behaviour refers to."""
    if kind == NODE_PROCESS:
        return f"proc:{label or '?'}"
    if kind == NODE_FILE:
        # tokens holding a digit (pids, temp suffixes, hex ids) -> '#'
        return "file:" + _NUMBERY.sub("#", label) if label else "file:?"
    if kind == NODE_NETFLOW:
        remote = label.split("->")[-1].strip() if "->" in label else label
        return f"net:{remote.rsplit(':', 1)[0]}"  # drop the (usually random) port
    return kind


class RarityBaseline:
    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k
        self.counts: pd.Series | None = None
        self.totals: pd.Series | None = None
        self.vocab = 1

    def _behaviours(self, nodes: pd.DataFrame, edges: dict, events: list[str]) -> pd.DataFrame:
        codes, _ = pd.factorize(
            pd.Series([generalize(k, lab) for k, lab in zip(nodes["kind"], nodes["label"])])
        )
        inbound = np.array([e in INBOUND_EVENTS for e in events], dtype=bool)[edges["event"]]
        actor = np.where(inbound, edges["dst"], edges["src"])
        other = np.where(inbound, edges["src"], edges["dst"])
        return pd.DataFrame(
            {"actor": codes[actor], "event": edges["event"], "other": codes[other]}
        )

    def fit(self, nodes, edges, events, mask=None) -> RarityBaseline:
        b = self._behaviours(nodes, edges, events)
        if mask is not None:
            b = b[mask]
        self.counts = b.groupby(["actor", "event", "other"]).size().rename("count")
        self.totals = b.groupby("actor").size().rename("total")
        self.vocab = max(len(self.counts), 1)
        return self

    def edge_scores(self, nodes, edges, events) -> np.ndarray:
        if self.counts is None:
            raise RuntimeError("call fit() first")
        b = self._behaviours(nodes, edges, events)
        b = b.join(self.counts, on=["actor", "event", "other"]).join(self.totals, on="actor")
        count = b["count"].fillna(0).to_numpy()
        total = b["total"].fillna(0).to_numpy()
        return -np.log((count + 1) / (total + self.vocab))

    def node_scores(self, nodes, edges, events, mask=None) -> pd.Series:
        """Score per node index (higher = more suspicious), for edges in `mask`."""
        s = self.edge_scores(nodes, edges, events)
        src, dst = edges["src"], edges["dst"]
        if mask is not None:
            s, src, dst = s[mask], src[mask], dst[mask]
        both = pd.DataFrame({"node": np.concatenate([src, dst]), "score": np.tile(s, 2)})
        top = both.sort_values("score", ascending=False).groupby("node").head(self.top_k)
        return top.groupby("node")["score"].mean().sort_values(ascending=False)
