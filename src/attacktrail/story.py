"""Turn a detector's alerts into attack stories: small connected incidents with a
readable timeline. Uses no labels.

1. Seeds: the `n_seeds` highest-scoring nodes.
2. Suspicious edges: edges whose surprise is in the top (1 - edge_q) of all scored
   edges (default: top 0.1%), kept per 15-minute window.
3. Members: seeds plus anything joined to a seed by a suspicious edge.
4. Hubs don't link: nodes touching more than `hub_degree` distinct neighbours (/dev/null,
   libc, /etc/group...) would glue unrelated activity together. Their edges to members
   are still shown as context, but never merge incidents.
5. Incidents are groups of suspicious EDGES: two edges join the same incident when they
   share a non-hub member node (and, if `gap_hours` is set, happened within that many
   hours of each other, so that a file like /tmp, touched by every attack, can't glue
   separate days together).
6. Ranking: by the strongest seed in the incident (`rank_by="max"`); v1 used the sum,
   which favoured big groups. Single-node alerts (a seed with no suspicious link) come
   last.

Defaults: rank_by="max", gap_hours=None. v1 (commit b7be7a0) was rank_by="sum". Both
options were added after looking at v1's output on the test period, and the default
was picked after comparing all four combinations there, so the README reports all four.
On CADETS, splitting by time gives cleaner one-break-in stories but buries attack 1's at
#80, so it is opt-in.

The timeline shows each suspicious action once, phrased from the process's side
("nginx RECVFROM 81.49.200.166:80"), with first time, last time and repeat count,
limited to the incident's own time span.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from .cdm import INBOUND_EVENTS


@dataclass
class Incident:
    rank: int
    score: float
    members: list[int]  # node idx: seeds and grown nodes in this incident
    seeds: list[int]
    edges: pd.DataFrame  # src, dst, event (int), score (max over its windows)
    start_ns: int | None = None  # time span of its suspicious edges (None = whole period)
    end_ns: int | None = None


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_incidents(
    src: np.ndarray, dst: np.ndarray, event: np.ndarray, edge_score: np.ndarray,
    node_score: pd.Series, window: np.ndarray | None = None, window_ns: int = 15 * 60 * 10**9,
    n_seeds: int = 100, edge_q: float = 0.999, hub_degree: int = 500,
    gap_hours: float | None = None, rank_by: str = "max",
) -> list[Incident]:
    """Inputs are per-edge arrays (one row per scored edge, repeats allowed), each edge's
    window number, and the node ranking. Returns incidents, singletons last."""
    if rank_by not in ("max", "sum"):
        raise ValueError("rank_by must be 'max' or 'sum'")
    seeds = [int(i) for i in node_score.head(n_seeds).index]
    seed_set = set(seeds)

    # distinct-neighbour degree over everything that was scored
    pairs = np.unique(np.stack([np.minimum(src, dst), np.maximum(src, dst)], 1), axis=0)
    degree = np.bincount(pairs.ravel(), minlength=int(max(src.max(), dst.max())) + 1)
    hub = degree > hub_degree

    thr = np.quantile(edge_score, edge_q)
    w = window if window is not None else np.zeros(len(src), dtype=np.int64)
    sus = pd.DataFrame({"src": src, "dst": dst, "event": event, "w": w, "score": edge_score})
    sus = (sus[sus["score"] >= thr]
           .groupby(["src", "dst", "event", "w"], as_index=False)["score"].max())

    s, d = sus["src"].to_numpy(), sus["dst"].to_numpy()
    touches_seed = np.isin(s, seeds) | np.isin(d, seeds)
    grown = set(np.concatenate([s[touches_seed], d[touches_seed]]).tolist())
    members = seed_set | {n for n in grown if not hub[n]}
    member_arr = np.fromiter(members, dtype=np.int64)

    shown = sus[np.isin(s, member_arr) | np.isin(d, member_arr)].reset_index(drop=True)
    # link edges through each non-hub member they share, chaining in time order
    uf = _UnionFind(len(shown))
    gap = None if gap_hours is None else gap_hours * 3600 * 10**9 / window_ns
    ends = pd.DataFrame({
        "node": np.concatenate([shown["src"], shown["dst"]]),
        "row": np.tile(np.arange(len(shown)), 2),
        "w": np.tile(shown["w"].to_numpy(), 2),
    })
    ends = ends[ends["node"].isin(member_arr) & ~hub[ends["node"].to_numpy()]]
    for _, g in ends.sort_values(["node", "w"]).groupby("node", sort=False):
        rows, ws = g["row"].to_numpy(), g["w"].to_numpy()
        for k in range(1, len(rows)):
            if gap is None or ws[k] - ws[k - 1] <= gap:
                uf.union(int(rows[k - 1]), int(rows[k]))
    shown["inc"] = [uf.find(i) for i in range(len(shown))]

    incidents, covered = [], set()
    for _, g in shown.groupby("inc"):
        # hubs are context, never members (a hub seed stays a single-node alert)
        nodes_in = sorted(n for n in set(g["src"]) | set(g["dst"]) if n in members and not hub[n])
        inc_seeds = [n for n in nodes_in if n in seed_set]
        if not inc_seeds:
            continue
        covered.update(inc_seeds)
        seed_scores = node_score.reindex(inc_seeds)
        score = float(seed_scores.max() if rank_by == "max" else seed_scores.sum())
        e = g.groupby(["src", "dst", "event"], as_index=False)["score"].max()
        span = (None, None) if window is None else (
            int(g["w"].min()) * window_ns, (int(g["w"].max()) + 1) * window_ns)
        incidents.append(Incident(0, score, nodes_in, inc_seeds, e, *span))

    # a seed in no multi-node incident is a single-node alert
    for n in seeds:
        if n not in covered:
            incidents.append(Incident(0, float(node_score[n]), [n], [n],
                                      sus.iloc[0:0][["src", "dst", "event", "score"]]))

    incidents.sort(key=lambda inc: (len(inc.members) <= 1, -inc.score, -len(inc.seeds)))
    for r, inc in enumerate(incidents, 1):
        inc.rank = r
    return incidents


def timeline(inc: Incident, edges: dict, nodes: pd.DataFrame, events: list[str],
             mask: np.ndarray | None = None) -> pd.DataFrame:
    """Readable, time-ordered actions of an incident from the raw (un-merged) edges,
    limited to the incident's own time span."""
    if inc.edges.empty:
        return pd.DataFrame(columns=["first", "last", "count", "actor", "action", "object",
                                     "score"])
    ends = np.unique(np.concatenate([inc.edges["src"], inc.edges["dst"]]))
    src, dst, ev, ts = edges["src"], edges["dst"], edges["event"], edges["ts"]
    keep = np.isin(src, ends) & np.isin(dst, ends)
    if mask is not None:
        keep &= mask
    if inc.start_ns is not None:
        keep &= (ts >= inc.start_ns) & (ts < inc.end_ns)
    raw = pd.DataFrame({"src": src[keep], "dst": dst[keep], "event": ev[keep], "ts": ts[keep]})
    agg = raw.groupby(["src", "dst", "event"]).agg(first=("ts", "min"), last=("ts", "max"),
                                                   count=("ts", "size")).reset_index()
    t = inc.edges.merge(agg, on=["src", "dst", "event"], how="left")

    label = nodes.set_index("idx")["label"]
    kind = nodes.set_index("idx")["kind"]
    rows = []
    for r in t.itertuples():
        name = events[r.event]
        # flow direction is object -> process for inbound events; phrase from the process
        actor, obj = (r.dst, r.src) if name in INBOUND_EVENTS else (r.src, r.dst)
        rows.append({
            "first": r.first, "last": r.last, "count": r.count,
            "actor": label.get(actor) or f"<{kind.get(actor)}>",
            "action": name.removeprefix("EVENT_"),
            "object": label.get(obj) or f"<unnamed {kind.get(obj)}>",
            "score": r.score,
        })
    return pd.DataFrame(rows).sort_values("first", kind="stable").reset_index(drop=True)


def _t(ns) -> str:
    if ns is None or pd.isna(ns):
        return "?"
    return datetime.fromtimestamp(int(ns) / 1e9, tz=UTC).strftime("%m-%d %H:%M:%S")


def render(incidents: list[Incident], timelines: dict[int, pd.DataFrame],
           nodes: pd.DataFrame, max_lines: int = 40) -> str:
    """Markdown report: one section per multi-node incident, then the singletons."""
    label = nodes.set_index("idx")["label"]
    kind = nodes.set_index("idx")["kind"]
    out = ["# AttackTrail incident report", ""]
    multi = [i for i in incidents if len(i.members) > 1]
    single = [i for i in incidents if len(i.members) == 1]
    out.append(f"{len(multi)} incidents, plus {len(single)} single-node alerts.\n")

    for inc in multi:
        tl = timelines.get(inc.rank, pd.DataFrame())
        span = f"{_t(tl['first'].min())} -> {_t(tl['last'].max())} UTC" if len(tl) else ""
        out.append(f"## Incident {inc.rank}: score {inc.score:.1f}, "
                   f"{len(inc.members)} nodes {span}")
        who = ", ".join(f"`{label.get(n) or '<' + kind.get(n) + '>'}`" for n in inc.seeds[:12])
        out.append(f"Top alerts: {who}\n")
        out.append("```")
        for r in tl.head(max_lines).itertuples():
            rep = f" (x{r.count})" if r.count and r.count > 1 else ""
            out.append(f"{_t(r.first)}  {r.actor:<14.14} {r.action:<18} {r.object}{rep}")
        if len(tl) > max_lines:
            out.append(f"... {len(tl) - max_lines} more actions")
        out.append("```\n")

    if single:
        out.append("## Single-node alerts (no suspicious link to other alerts)")
        out += [f"- {i.rank}. `{label.get(i.members[0]) or '<' + kind.get(i.members[0]) + '>'}`"
                f" ({kind.get(i.members[0])}), score {i.score:.1f}" for i in single]
    return "\n".join(out) + "\n"


def to_json(incidents: list[Incident], timelines: dict[int, pd.DataFrame],
            nodes: pd.DataFrame, events: list[str], attack_of: dict | None = None,
            max_lines: int = 60) -> list[dict]:
    """Multi-node incidents as plain data for the dashboard. `attack_of` (node idx ->
    attack name) comes from the labels and is only shown as an optional answer key."""
    label = nodes.set_index("idx")["label"]
    kind = nodes.set_index("idx")["kind"]
    attack_of = attack_of or {}
    out = []
    for inc in incidents:
        if len(inc.members) <= 1:
            continue
        ids = set(inc.members) | set(inc.edges["src"]) | set(inc.edges["dst"])
        seeds = set(inc.seeds)
        tl = timelines.get(inc.rank, pd.DataFrame())
        out.append({
            "rank": inc.rank, "score": round(inc.score, 3),
            "start": _t(tl["first"].min()) if len(tl) else "",
            "end": _t(tl["last"].max()) if len(tl) else "",
            "nodes": [{
                "id": int(n), "label": str(label.get(n) or ""), "kind": str(kind.get(n)),
                "seed": n in seeds, "member": n in inc.members,
                "attack": attack_of.get(n, ""),
            } for n in sorted(ids)],
            "links": [{"src": int(r.src), "dst": int(r.dst),
                       "event": events[r.event].removeprefix("EVENT_"),
                       "score": round(float(r.score), 3)} for r in inc.edges.itertuples()],
            "timeline": [{"time": _t(r.first), "count": int(r.count) if r.count == r.count else 0,
                          "actor": r.actor, "action": r.action, "object": r.object}
                         for r in tl.head(max_lines).itertuples()],
            "more": max(0, len(tl) - max_lines),
        })
    return out


def judge(incidents: list[Incident], malicious: pd.DataFrame) -> pd.DataFrame:
    """For each incident: how many members are attack nodes, and which attacks. Uses the
    labels, so only for evaluation."""
    attack_of = dict(zip(malicious["idx"], malicious["attack"]))
    rows = []
    for inc in incidents:
        hits = [attack_of[n] for n in inc.members if n in attack_of]
        rows.append({
            "rank": inc.rank, "nodes": len(inc.members), "attack_nodes": len(hits),
            "purity": len(hits) / len(inc.members),
            "attacks": "; ".join(sorted({h[:22] for h in hits})),
        })
    return pd.DataFrame(rows)
