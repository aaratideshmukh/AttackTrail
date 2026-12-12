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
