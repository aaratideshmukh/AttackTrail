from pathlib import Path

import numpy as np
import pandas as pd

from attacktrail.baseline import RarityBaseline, generalize
from attacktrail.explore import summarize

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_cadets.json"


def test_generalize_collapses_random_parts():
    assert generalize("file", "/tmp/tmp8f3a1") == generalize("file", "/tmp/tmp77c02")
    assert generalize("file", "/etc/passwd") == "file:/etc/passwd"
    assert generalize("netflow", "10.0.0.5:80 -> 1.2.3.4:51234") == "net:1.2.3.4"
    assert generalize("process", "nginx") == "proc:nginx"


def _toy_graph():
    """nginx writes its log all day (normal); then, once, reads /etc/passwd (odd)."""
    nodes = pd.DataFrame(
        {
            "kind": ["process", "file", "file"],
            "label": ["nginx", "/var/log/nginx/access.log", "/etc/passwd"],
        }
    )
    events = ["EVENT_WRITE", "EVENT_READ"]
    n_normal = 50
    # train: 50 log writes. test: 5 more log writes + 1 passwd read (file -> nginx)
    src = [0] * n_normal + [0] * 5 + [2]
    dst = [1] * n_normal + [1] * 5 + [0]
    evt = [0] * n_normal + [0] * 5 + [1]
    ts = list(range(len(src)))
    edges = {"src": np.array(src), "dst": np.array(dst), "event": np.array(evt),
             "ts": np.array(ts)}
    train = edges["ts"] < n_normal
    return nodes, edges, events, train


def test_rare_behaviour_scores_higher_than_routine():
    nodes, edges, events, train = _toy_graph()
    model = RarityBaseline(top_k=1).fit(nodes, edges, events, mask=train)

    scores = model.edge_scores(nodes, edges, events)
    assert scores[-1] > scores[-2]  # passwd read is far rarer than another log write

    ranked = model.node_scores(nodes, edges, events, mask=~train)
    assert ranked.index[0] in (0, 2)  # nginx or /etc/passwd tops the list
    assert ranked[2] > ranked[1]  # /etc/passwd more suspicious than the log file


def test_explorer_counts_fixture():
    s = summarize([FIXTURE])
    assert s.records == 8  # the broken line is skipped
    assert s.kinds["Event"] == 4
    assert s.busiest["vUgefal"] == 2
    assert s.first_ts < s.last_ts
    assert "EVENT_EXECUTE" in s.report()
