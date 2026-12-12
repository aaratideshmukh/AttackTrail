"""Turn a detector's alerts into attack stories: small connected incidents with a
readable timeline.

Design (fixed before looking at any story output; uses no labels):

1. Seeds: the `n_seeds` highest-scoring nodes.
2. Suspicious edges: edges whose surprise is in the top (1 - edge_q) of all scored
   edges (default: top 0.1%).
3. Grow: an incident's members are seeds plus anything joined to a seed by a
   suspicious edge, and suspicious edges among members link them into incidents
   (connected components).
4. Hubs don't link: nodes touching more than `hub_degree` distinct neighbours (/dev/null,
   libc, /etc/group...) would glue unrelated activity together. Their suspicious edges
   to members are still shown in the timeline as context, but never merge incidents.
5. Incidents are ranked by the summed scores of the seeds they contain. Singletons (a
   seed with no suspicious link) are kept but listed separately.

The timeline shows each suspicious action once, phrased from the process's side
("nginx RECVFROM 81.49.200.166:80"), with first time, last time and repeat count.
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
    members: list[int]  # node idx, seeds and grown nodes
    seeds: list[int]
    edges: pd.DataFrame  # src, dst, event (int), score (max over windows)


def _components(n_nodes_hint: list[int], links: np.ndarray) -> dict[int, int]:
    """Union-find over the given node ids; links is an (m, 2) array."""
    parent = {n: n for n in n_nodes_hint}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {n: find(n) for n in parent}


def build_incidents(
    src: np.ndarray, dst: np.ndarray, event: np.ndarray, edge_score: np.ndarray,
    node_score: pd.Series, n_seeds: int = 100, edge_q: float = 0.999,
    hub_degree: int = 500,
) -> list[Incident]:
    """Inputs are per-edge arrays (one row per scored edge, repeats allowed) and the
    node ranking; returns incidents sorted by score, singletons last."""
    seeds = [int(i) for i in node_score.head(n_seeds).index]
    seed_set = set(seeds)

    # distinct-neighbour degree over everything that was scored
    pairs = np.unique(np.stack([np.minimum(src, dst), np.maximum(src, dst)], 1), axis=0)
    degree = np.bincount(pairs.ravel(), minlength=int(max(src.max(), dst.max())) + 1)
    hub = degree > hub_degree

    thr = np.quantile(edge_score, edge_q)
    sus = pd.DataFrame({"src": src, "dst": dst, "event": event, "score": edge_score})
    sus = sus[sus["score"] >= thr].groupby(["src", "dst", "event"], as_index=False)["score"].max()

    s, d = sus["src"].to_numpy(), sus["dst"].to_numpy()
    touches_seed = np.isin(s, seeds) | np.isin(d, seeds)
    grown = set(np.concatenate([s[touches_seed], d[touches_seed]]).tolist())
    members = seed_set | {n for n in grown if not hub[n]}
    member_arr = np.fromiter(members, dtype=np.int64)

    in_s, in_d = np.isin(s, member_arr), np.isin(d, member_arr)
    linking = in_s & in_d & ~hub[s] & ~hub[d]
    comp = _components(sorted(members), np.stack([s[linking], d[linking]], 1))

    # every suspicious edge with at least one member end belongs to that member's incident
    shown = sus[in_s | in_d].copy()
    shown["comp"] = [comp[a] if a in comp else comp[b]
                     for a, b in zip(shown["src"], shown["dst"])]

    by_comp: dict[int, list[int]] = {}
    for n, c in comp.items():
        by_comp.setdefault(c, []).append(n)

    incidents = []
    for c, nodes_in in by_comp.items():
        inc_seeds = [n for n in nodes_in if n in seed_set]
        if not inc_seeds:
            continue
        score = float(node_score.reindex(inc_seeds).sum())
        edges = shown[shown["comp"] == c].drop(columns="comp").reset_index(drop=True)
        incidents.append(Incident(0, score, sorted(nodes_in), sorted(inc_seeds), edges))

    incidents.sort(key=lambda inc: (len(inc.members) == 1, -inc.score))
    for r, inc in enumerate(incidents, 1):
        inc.rank = r
    return incidents


def timeline(inc: Incident, edges: dict, nodes: pd.DataFrame, events: list[str],
             mask: np.ndarray | None = None) -> pd.DataFrame:
    """Readable, time-ordered actions of an incident from the raw (un-merged) edges."""
    if inc.edges.empty:
        return pd.DataFrame(columns=["first", "last", "count", "actor", "action", "object",
                                     "score"])
    ends = np.unique(np.concatenate([inc.edges["src"], inc.edges["dst"]]))
    src, dst, ev, ts = edges["src"], edges["dst"], edges["event"], edges["ts"]
    keep = np.isin(src, ends) & np.isin(dst, ends)
    if mask is not None:
        keep &= mask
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
