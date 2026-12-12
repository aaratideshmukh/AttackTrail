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


def _count(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, counts = np.unique(keys, return_counts=True)
    return uniq, counts


def _lookup(uniq: np.ndarray, counts: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """counts[uniq == key] for every key (0 where unseen), via binary search."""
    if len(uniq) == 0:
        return np.zeros(len(keys), dtype=np.int64)
    pos = np.clip(np.searchsorted(uniq, keys), 0, len(uniq) - 1)
    return np.where(uniq[pos] == keys, counts[pos], 0)


class RarityBaseline:
    """Rarity scorer, all in NumPy (39M edges fit in a few GB). Two versions, both
    reported in the README; the GNN is compared against the stronger one (v1).

    v1 (default): two separate scales.
        known process:    -log((count + 1) / (total + distinct + 1))
        unknown process:  -log(p_global(action))
      Weakness: every never-seen action by a new process hits the same ceiling, and a
      known process doing something new can never outrank that ceiling.

    v2: one scale. Each process's habits are a probability over actions, smoothed
    toward what is normal for ANY process (a Dirichlet prior with weight `alpha`):

        p_global(action)        = (count_any(action) + 1) / (N + n_actions + 1)
        p(action | process)     = (count(process, action) + alpha * p_global) / (total + alpha)
        score                   = -log p(action | process)

    * a process never seen in training falls back to p_global: a new program reading a
      common file scores low, one calling an IP nobody ever called scores high;
    * a busy, predictable process (large `total`) doing something it never did scores
      HIGHER than a newcomer doing the same thing, which is what an exploited server
      looks like. Weakness: busy scanners (find, lsof) touch new files all day, and
      their size inflates every one of those surprises.
    """

    def __init__(self, top_k: int = 3, alpha: float = 1.0, version: int = 1) -> None:
        if version not in (1, 2):
            raise ValueError("version must be 1 or 2")
        self.top_k = top_k
        self.alpha = alpha
        self.version = version
        self._fitted = False

    def _behaviours(self, nodes: pd.DataFrame, edges: dict, events: list[str]):
        codes, uniques = pd.factorize(
            pd.Series([generalize(k, lab) for k, lab in zip(nodes["kind"], nodes["label"])])
        )
        stride = max(len(events), 1) * max(len(uniques), 1)
        inbound = np.array([e in INBOUND_EVENTS for e in events], dtype=bool)[edges["event"]]
        actor = codes[np.where(inbound, edges["dst"], edges["src"])].astype(np.int64)
        other = codes[np.where(inbound, edges["src"], edges["dst"])].astype(np.int64)
        # what was done, to what: event * n_codes + other  (< stride)
        action = edges["event"].astype(np.int64) * max(len(uniques), 1) + other
        behaviour = actor * stride + action  # ... and by whom
        return actor, action, behaviour

    def fit(self, nodes, edges, events, mask=None) -> RarityBaseline:
        actor, action, behaviour = self._behaviours(nodes, edges, events)
        if mask is not None:
            actor, action, behaviour = actor[mask], action[mask], behaviour[mask]
        self.beh_keys, self.beh_counts = _count(behaviour)
        self.act_keys, self.act_counts = _count(action)
        self.actor_keys, self.actor_totals = _count(actor)
        # distinct behaviours per actor (v1): each behaviour key belongs to one actor
        beh_actor = actor[np.unique(behaviour, return_index=True)[1]]
        self.distinct_keys, self.distinct_counts = _count(beh_actor)
        self.n_total = len(behaviour)
        self.n_actions = len(self.act_keys)
        self._fitted = True
        return self

    def edge_scores(self, nodes, edges, events) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit() first")
        actor, action, behaviour = self._behaviours(nodes, edges, events)
        count = _lookup(self.beh_keys, self.beh_counts, behaviour)
        total = _lookup(self.actor_keys, self.actor_totals, actor)
        common = _lookup(self.act_keys, self.act_counts, action)
        p_global = (common + 1) / (self.n_total + self.n_actions + 1)
        if self.version == 2:
            return -np.log((count + self.alpha * p_global) / (total + self.alpha))

        distinct = _lookup(self.distinct_keys, self.distinct_counts, actor)
        known = total > 0
        scores = -np.log(p_global)  # unknown process: how common is this for anyone
        scores[known] = -np.log((count[known] + 1) / (total[known] + distinct[known] + 1))
        return scores

    def node_scores(self, nodes, edges, events, mask=None) -> pd.Series:
        """Score per node index (higher = more suspicious) from the edges in `mask`:
        the mean of each node's top-k most surprising edges."""
        s = self.edge_scores(nodes, edges, events)
        src, dst = edges["src"], edges["dst"]
        if mask is not None:
            s, src, dst = s[mask], src[mask], dst[mask]
        return topk_node_scores(src, dst, s, self.top_k)


def topk_node_scores(src: np.ndarray, dst: np.ndarray, edge_score: np.ndarray,
                     top_k: int) -> pd.Series:
    """Node score = mean of its top-k edge scores (an edge counts for both endpoints).
    Shared by every detector so they are compared on equal terms."""
    node = np.concatenate([src, dst])
    score = np.concatenate([edge_score, edge_score])
    order = np.lexsort((-score, node))  # by node, then highest score first
    node, score = node[order], score[order]
    starts = np.flatnonzero(np.r_[True, node[1:] != node[:-1]])
    rank = np.arange(len(node)) - np.repeat(starts, np.diff(np.r_[starts, len(node)]))
    keep = rank < top_k
    out = pd.Series(score[keep]).groupby(node[keep]).mean()
    return out.sort_values(ascending=False)
