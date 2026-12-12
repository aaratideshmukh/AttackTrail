from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from attacktrail.baseline import RarityBaseline, generalize
from attacktrail.evaluate import evaluate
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


@pytest.mark.parametrize("version", [1, 2])
def test_rare_behaviour_scores_higher_than_routine(version):
    nodes, edges, events, train = _toy_graph()
    model = RarityBaseline(top_k=1, version=version).fit(nodes, edges, events, mask=train)

    scores = model.edge_scores(nodes, edges, events)
    assert scores[-1] > scores[-2]  # passwd read is far rarer than another log write

    ranked = model.node_scores(nodes, edges, events, mask=~train)
    assert ranked.index[0] in (0, 2)  # nginx or /etc/passwd tops the list
    assert ranked[2] > ranked[1]  # /etc/passwd more suspicious than the log file


@pytest.mark.parametrize("version", [1, 2])
def test_unknown_program_judged_by_how_common_its_actions_are(version):
    # train: nginx reads /etc/hosts a lot. test: a NEW program also reads /etc/hosts
    # (common action, low score) and calls an IP nobody ever called (rare, high score)
    nodes = pd.DataFrame(
        {
            "kind": ["process", "file", "process", "netflow"],
            "label": ["nginx", "/etc/hosts", "vUgefal", "10.0.0.5:4444 -> 139.123.0.113:80"],
        }
    )
    events = ["EVENT_READ", "EVENT_CONNECT"]
    src = [1] * 20 + [1, 2]  # reads flow file -> process; connect flows process -> net
    dst = [0] * 20 + [2, 3]
    evt = [0] * 20 + [0, 1]
    edges = {"src": np.array(src), "dst": np.array(dst), "event": np.array(evt),
             "ts": np.arange(22)}
    train = edges["ts"] < 20
    model = RarityBaseline(version=version).fit(nodes, edges, events, mask=train)
    s = model.edge_scores(nodes, edges, events)
    assert s[21] > s[20]  # calling a never-seen IP beats reading a common file
    # by design, being new is not suspicious on its own (benign programs start all the
    # time): a new program doing a common thing scores like routine activity
    assert s[20] < 0.1 and s[21] > 2


def test_evaluate_perfect_and_reversed_rankings():
    malicious = pd.DataFrame({"idx": [7, 8], "attack": ["a", "b"]})
    cand = np.arange(10)
    perfect = pd.Series(1.0, index=cand)
    perfect[7], perfect[8] = 10.0, 9.0  # distinct scores: no ties to average over
    r = evaluate(perfect, malicious, cand, ks=(2, 5))
    assert r.roc_auc == 1.0 and r.avg_precision == 1.0
    assert r.recall_at == {2: 1.0, 5: 1.0}
    assert set(r.per_attack["best_rank"]) == {1, 2}

    reversed_ = pd.Series(np.where(np.isin(cand, [7, 8]), 0.0, 1.0), index=cand)
    r = evaluate(reversed_, malicious, cand, ks=(2,))
    assert r.roc_auc == 0.0 and r.recall_at[2] == 0.0
    assert "ROC AUC" in str(r)


def test_evaluate_never_breaks_ties_in_our_favour():
    # all 10 nodes tied: an attack node's expected rank is the middle (5.5), and the
    # expected share of attack nodes in the top 5 is 5/10
    malicious = pd.DataFrame({"idx": [0], "attack": ["a"]})
    cand = np.arange(10)
    r = evaluate(pd.Series(np.ones(10), index=cand), malicious, cand, ks=(5,))
    assert r.per_attack["best_rank"].iloc[0] == 5.5
    assert r.recall_at[5] == 0.5


def test_cli_baseline_runs_end_to_end(tmp_path):
    from attacktrail.cli import main

    graph = tmp_path / "g"
    assert main(["ingest", str(FIXTURE), "-o", str(graph)]) == 0
    root = Path(__file__).parents[1]
    assert main(["baseline", str(graph), "--labels", str(root / "labels" / "cadets_e3.toml"),
                 "-o", str(tmp_path / "run")]) == 0
    assert (tmp_path / "run" / "report.txt").exists()
    assert (tmp_path / "run" / "top_alerts.csv").exists()


def test_explorer_counts_fixture():
    s = summarize([FIXTURE])
    assert s.records == 8  # the broken line is skipped
    assert s.kinds["Event"] == 4
    assert s.busiest["vUgefal"] == 2
    assert s.first_ts < s.last_ts
    assert "EVENT_EXECUTE" in s.report()
