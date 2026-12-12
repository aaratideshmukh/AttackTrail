import numpy as np
import pandas as pd

from attacktrail.baseline import topk_node_scores
from attacktrail.story import build_incidents, judge, render, timeline

EVENTS = ["EVENT_RECVFROM", "EVENT_WRITE", "EVENT_EXECUTE", "EVENT_CONNECT", "EVENT_READ"]
RECV, WRITE, EXEC, CONN, READ = range(5)


def _toy():
    """Attack chain 1->0->2->3->4 (outside IP -> nginx -> /tmp/x -> x -> C2), x also
    writes /dev/null (node 5), which 600 benign programs (6..605) write to as well.
    Unrelated benign oddity: `links` (700) reads a strange file (701)."""
    labels = {0: "nginx", 1: "10.0.0.5:80 -> 81.49.200.166:4444", 2: "/tmp/x", 3: "x",
              4: "10.0.0.5:5555 -> 139.123.0.113:80", 5: "/dev/null", 700: "links",
              701: "/home/u/.links/odd"}
    kinds = {0: "process", 1: "netflow", 2: "file", 3: "process", 4: "netflow", 5: "file",
             700: "process", 701: "file"}
    idx = list(range(702))
    nodes = pd.DataFrame({"idx": idx,
                          "kind": [kinds.get(i, "process") for i in idx],
                          "label": [labels.get(i, f"benign{i}") for i in idx]})
    rows = [(1, 0, RECV, 9.0), (0, 2, WRITE, 9.0), (2, 3, EXEC, 9.0), (3, 4, CONN, 9.0),
            (3, 5, WRITE, 9.0), (701, 700, READ, 9.0)]
    rows += [(b, 5, WRITE, 0.1) for b in range(6, 606)]
    a = np.array(rows)
    src, dst, ev = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int)
    score = a[:, 3]
    edges = {"src": src, "dst": dst, "event": ev, "ts": np.arange(len(src)) * 10**9}
    return nodes, edges, score


def test_attack_chain_becomes_one_incident_and_hub_does_not_glue():
    _nodes, edges, score = _toy()
    ns = topk_node_scores(edges["src"], edges["dst"], score, top_k=1)
    inc = build_incidents(edges["src"], edges["dst"], edges["event"], score, ns,
                          n_seeds=8, edge_q=0.995, hub_degree=100)
    groups = [set(i.members) for i in inc]
    assert {0, 1, 2, 3, 4} in groups  # the whole chain, nothing else
    assert {700, 701} in groups  # the benign oddity stays separate
    assert {5} in groups  # the hub is only a single-node alert
    assert [len(i.members) for i in inc] == sorted((len(i.members) for i in inc),
                                                   key=lambda n: n == 1)  # singletons last
    chain = next(i for i in inc if set(i.members) == {0, 1, 2, 3, 4})
    # the hub edge is shown as context in the chain's timeline even though it can't link
    assert ((chain.edges["src"] == 3) & (chain.edges["dst"] == 5)).any()


def test_timeline_reads_like_a_story():
    nodes, edges, score = _toy()
    ns = topk_node_scores(edges["src"], edges["dst"], score, top_k=1)
    inc = build_incidents(edges["src"], edges["dst"], edges["event"], score, ns,
                          n_seeds=8, edge_q=0.995, hub_degree=100)
    chain = next(i for i in inc if 0 in i.members)
    tl = timeline(chain, edges, nodes, EVENTS)
    lines = list(zip(tl["actor"], tl["action"], tl["object"]))
    assert lines[:4] == [
        ("nginx", "RECVFROM", "10.0.0.5:80 -> 81.49.200.166:4444"),
        ("nginx", "WRITE", "/tmp/x"),
        ("x", "EXECUTE", "/tmp/x"),  # phrased from the process's side
        ("x", "CONNECT", "10.0.0.5:5555 -> 139.123.0.113:80"),
    ]
    md = render(inc, {chain.rank: tl}, nodes)
    assert "nginx" in md and "EXECUTE" in md and "single-node" in md.lower()


def _two_day_toy():
    """Day 1 (window 0): nginx(0) writes /tmp/a(1), a(2) runs it, both touch /tmp(10).
    Day 4 (window 300): nginx(3) writes /tmp/b(4), b(5) runs it, both touch /tmp(10)."""
    e = [(0, 1, WRITE, 9.0, 0), (1, 2, EXEC, 9.0, 0), (0, 10, WRITE, 9.0, 0),
         (2, 10, WRITE, 9.0, 1),
         (3, 4, WRITE, 9.0, 300), (4, 5, EXEC, 9.0, 300), (3, 10, WRITE, 9.0, 300),
         (5, 10, WRITE, 9.0, 301)]
    a = np.array(e)
    return (a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3],
            a[:, 4].astype(int))


def test_time_gap_splits_separate_break_ins():
    src, dst, ev, score, win = _two_day_toy()
    ns = topk_node_scores(src, dst, score, top_k=1)
    split = build_incidents(src, dst, ev, score, ns, window=win, n_seeds=7, edge_q=0.0,
                            gap_hours=2.0)
    multi = [set(i.members) for i in split if len(i.members) > 1]
    assert sorted(multi, key=min) == [{0, 1, 2, 10}, {3, 4, 5, 10}]  # /tmp in both stories
    day1 = next(i for i in split if 0 in i.members)
    assert day1.start_ns == 0 and day1.end_ns == 2 * 15 * 60 * 10**9

    joined = build_incidents(src, dst, ev, score, ns, window=win, n_seeds=7, edge_q=0.0,
                             gap_hours=None)
    assert [set(i.members) for i in joined if len(i.members) > 1] == [{0, 1, 2, 3, 4, 5, 10}]


def test_rank_by_max_puts_the_strongest_alert_first():
    # blob: process 0 touches files 1..6 (score 5 each); pair: 20 -> 21 (score 9)
    e = [(0, f, WRITE, 5.0) for f in range(1, 7)] + [(20, 21, EXEC, 9.0)]
    a = np.array(e)
    src, dst, ev, score = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3]
    ns = topk_node_scores(src, dst, score, top_k=1)
    first = {
        how: build_incidents(src, dst, ev, score, ns, n_seeds=9, edge_q=0.0,
                             rank_by=how)[0].members
        for how in ("sum", "max")
    }
    assert first["sum"] == [0, 1, 2, 3, 4, 5, 6]  # 7 seeds x 5 = 35 > 18
    assert first["max"] == [20, 21]  # strongest alert 9 > 5


def test_judge_measures_purity():
    _nodes, edges, score = _toy()
    ns = topk_node_scores(edges["src"], edges["dst"], score, top_k=1)
    inc = build_incidents(edges["src"], edges["dst"], edges["event"], score, ns,
                          n_seeds=8, edge_q=0.995, hub_degree=100)
    bad = pd.DataFrame({"idx": [0, 2, 3], "attack": ["toy attack"] * 3})
    j = judge(inc, bad).set_index("rank")
    chain = next(i for i in inc if 0 in i.members)
    assert j.loc[chain.rank, "attack_nodes"] == 3
    assert j.loc[chain.rank, "purity"] == 3 / 5
