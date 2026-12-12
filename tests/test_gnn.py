import numpy as np
import pandas as pd
import torch

from attacktrail import gnn
from attacktrail.features import build_features, gather, node_tokens


def test_tokens_describe_the_node_without_its_exact_identity():
    assert node_tokens("process", "nginx") == ["kind:process", "proc:nginx"]
    toks = node_tokens("file", "/usr/share/man/man1/cu.1.gz")
    assert "dir:/usr/share" in toks and "ext:.gz" in toks
    assert "file:/usr/share/man/man#/cu.#.gz" in toks
    net = node_tokens("netflow", "128.55.12.73:26292 -> 76.56.184.25:80")
    assert {"ip24:76.56.184", "rport:80", "lport:eph", "net:external"} <= set(net)
    assert "net:internal" in node_tokens("netflow", "10.0.0.1:5 -> 128.55.12.10:22")


def test_gather_slices_csr_rows():
    ids = np.arange(10)
    offsets = np.array([0, 2, 5, 10])  # rows: [0,1] [2,3,4] [5..9]
    flat, off = gather(ids, offsets, np.array([2, 0]))
    assert flat.tolist() == [5, 6, 7, 8, 9, 0, 1] and off.tolist() == [0, 5]


def test_windows_merge_repeats_and_split_by_time():
    w = gnn.WINDOW_NS
    edges = {
        "src": np.array([0, 0, 0, 1]), "dst": np.array([1, 1, 1, 2]),
        "event": np.array([0, 0, 0, 1]), "ts": np.array([1, 2, w + 1, w + 2]),
    }
    wins = gnn.make_windows(edges, np.ones(4, dtype=bool))
    assert len(wins) == 2
    assert len(wins.get(0)[0]) == 1  # the two repeats in window 0 merged
    assert len(wins.get(1)[0]) == 2


def _toy():
    """Routine: nginx reads a web page and writes its log; cron runs /bin/sh.
    Test window adds the attack pattern: nginx EXECUTES /tmp/x."""
    nodes = pd.DataFrame({
        "idx": range(6),
        "kind": ["process", "file", "file", "process", "file", "file"],
        "label": ["nginx", "/var/www/index.html", "/var/log/nginx/access.log", "cron",
                  "/bin/sh", "/tmp/x"],
    })
    events = ["EVENT_READ", "EVENT_WRITE", "EVENT_EXECUTE"]
    routine = [(1, 0, 0), (0, 2, 1), (4, 3, 2)]  # (src, dst, event), flow-directed
    rows = []
    for w in range(30):
        rows += [(s, d, e, w * gnn.WINDOW_NS + 1) for s, d, e in routine]
    test_t = 30 * gnn.WINDOW_NS + 1
    rows += [(s, d, e, test_t) for s, d, e in routine] + [(5, 0, 2, test_t)]
    arr = np.array(rows)
    edges = {"src": arr[:, 0], "dst": arr[:, 1], "event": arr[:, 2], "ts": arr[:, 3]}
    return nodes, edges, events, test_t


def test_gnn_learns_routine_and_flags_nginx_executing_tmp_file():
    nodes, edges, events, test_t = _toy()
    train_w = gnn.make_windows(edges, edges["ts"] < test_t)
    test_w = gnn.make_windows(edges, edges["ts"] >= test_t)
    ids, offsets = build_features(nodes)

    model = gnn.EdgeTypeGNN(n_events=len(events), dim=16)
    info = gnn.train(model, train_w, ids, offsets, epochs=60, lr=1e-2, val_frac=0.0,
                     log=lambda *_: None)
    assert info["history"][-1]["train_loss"] < info["history"][0]["train_loss"]

    s = gnn.edge_scores(model, test_w, ids, offsets)
    src, dst = test_w.src, test_w.dst
    attack = (src == 5) & (dst == 0)
    assert s[attack][0] > 5 * s[~attack].max()  # far more surprising than any routine edge

    ranked = gnn.node_scores(model, test_w, ids, offsets, top_k=1)
    assert set(ranked.index[:2]) == {0, 5}  # nginx and /tmp/x top the list


def test_training_is_reproducible():
    nodes, edges, events, test_t = _toy()
    train_w = gnn.make_windows(edges, edges["ts"] < test_t)
    ids, offsets = build_features(nodes)
    runs = []
    for _ in range(2):
        model = gnn.EdgeTypeGNN(n_events=len(events), dim=8)
        gnn.train(model, train_w, ids, offsets, epochs=2, seed=7, log=lambda *_: None)
        runs.append(torch.cat([p.flatten() for p in model.parameters()]))
    assert torch.equal(runs[0], runs[1])
