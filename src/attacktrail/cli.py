"""Command line entry point: `attacktrail <command> ...`."""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from .explore import summarize
from .graph import ProvenanceGraph


def _expand(patterns: list[str]) -> list[Path] | None:
    # glob.glob (unlike Path.glob) accepts absolute patterns such as C:\data\*.json
    files = [Path(p) for pattern in patterns for p in sorted(glob.glob(pattern))] or [
        Path(p) for p in patterns
    ]
    # a pattern like "*.json*" also catches the downloaded .tar.gz archives: skip them
    files = [f for f in files if not f.name.endswith((".gz", ".tar", ".zip", ".pdf"))]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print(f"Not found: {', '.join(missing)}", file=sys.stderr)
        return None
    return files


def cmd_explore(args: argparse.Namespace) -> int:
    files = _expand(args.inputs)
    if files is None:
        return 1
    print(summarize(files, limit=args.limit).report(top=args.top))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    files = _expand(args.inputs)
    if files is None:
        return 1
    print(f"Reading {len(files)} file(s)...")
    g = ProvenanceGraph.from_cdm(files)
    g.save(args.out)
    print(g.summary())
    print(f"Saved to {args.out}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    import time

    import numpy as np

    from .baseline import RarityBaseline
    from .evaluate import evaluate
    from .graph import load
    from .labels import _ns, label_nodes, load_attacks

    t0 = time.time()
    nodes, edges, events = load(args.graph)
    split = _ns(args.train_until)
    ts = edges["ts"]
    train, test = (ts > 0) & (ts < split), ts >= split
    print(f"loaded {len(nodes):,} nodes, {len(ts):,} edges | "
          f"train {train.sum():,} edges before {args.train_until}, test {test.sum():,} after")

    model = RarityBaseline(top_k=args.top_k, version=args.version)
    model.fit(nodes, edges, events, mask=train)
    scores = model.node_scores(nodes, edges, events, mask=test)
    malicious = label_nodes(nodes, edges, load_attacks(args.labels))
    candidates = np.concatenate([edges["src"][test], edges["dst"][test]])
    report = evaluate(scores, malicious, candidates)
    print(report)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    top = scores.head(args.save_top).rename("score").to_frame()
    top = top.join(nodes.set_index("idx")[["kind", "label"]])
    top["is_attack"] = top.index.isin(malicious["idx"])
    top.index.name = "idx"
    top.to_csv(out / "top_alerts.csv")
    (out / "report.txt").write_text(str(report) + "\n", encoding="utf-8")
    print(f"\nsaved {out / 'report.txt'} and top {args.save_top} alerts "
          f"({time.time() - t0:.0f}s)")
    return 0


def cmd_gnn(args: argparse.Namespace) -> int:
    import json
    import time

    import numpy as np
    import torch

    from . import gnn
    from .evaluate import evaluate
    from .features import build_features
    from .graph import load
    from .labels import _ns, label_nodes, load_attacks

    t0 = time.time()
    if args.threads:
        torch.set_num_threads(args.threads)
    nodes, edges, events = load(args.graph)
    split = _ns(args.train_until)
    ts = edges["ts"]
    train_w = gnn.make_windows(edges, (ts > 0) & (ts < split))
    test_w = gnn.make_windows(edges, ts >= split)
    print(f"windows: {len(train_w)} train ({len(train_w.src):,} edges), "
          f"{len(test_w)} test ({len(test_w.src):,} edges) [{time.time() - t0:.0f}s]")
    ids, offsets = build_features(nodes)
    print(f"node features built [{time.time() - t0:.0f}s]")

    model = gnn.EdgeTypeGNN(n_events=len(events), dim=args.dim, seed=args.seed)
    info = gnn.train(model, train_w, ids, offsets, epochs=args.epochs, lr=args.lr,
                     seed=args.seed)
    print(f"trained [{time.time() - t0:.0f}s]")

    scores = gnn.node_scores(model, test_w, ids, offsets, top_k=args.top_k)
    malicious = label_nodes(nodes, edges, load_attacks(args.labels))
    report = evaluate(scores, malicious, np.concatenate([test_w.src, test_w.dst]))
    print(report)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "report.txt").write_text(str(report) + "\n", encoding="utf-8")
    (out / "history.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    config = {"dim": args.dim, "n_events": len(events), "train_until": args.train_until,
              "top_k": args.top_k, "seed": args.seed}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    top = scores.head(args.save_top).rename("score").to_frame()
    top = top.join(nodes.set_index("idx")[["kind", "label"]])
    top["is_attack"] = top.index.isin(malicious["idx"])
    top.index.name = "idx"
    top.to_csv(out / "top_alerts.csv")
    print(f"\nsaved model, report and top {args.save_top} alerts to {out} "
          f"({(time.time() - t0) / 60:.1f} min)")
    return 0


def cmd_story(args: argparse.Namespace) -> int:
    import json
    import time

    import torch

    from . import gnn, story
    from .baseline import topk_node_scores
    from .features import build_features
    from .graph import load
    from .labels import _ns, label_nodes, load_attacks

    t0 = time.time()
    run = Path(args.run)
    cfg_file = run / "config.json"
    cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    nodes, edges, events = load(args.graph)
    train_until = cfg.get("train_until", "2018-04-06T00:00:00Z")
    test_mask = edges["ts"] >= _ns(train_until)
    test_w = gnn.make_windows(edges, test_mask)
    ids, offsets = build_features(nodes)
    model = gnn.EdgeTypeGNN(n_events=cfg.get("n_events", len(events)), dim=cfg.get("dim", 64))
    model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
    es = gnn.edge_scores(model, test_w, ids, offsets)
    ns = topk_node_scores(test_w.src, test_w.dst, es, cfg.get("top_k", 3))
    print(f"scored {len(es):,} edges with the saved model [{time.time() - t0:.0f}s]")

    incidents = story.build_incidents(
        test_w.src, test_w.dst, test_w.event, es, ns,
        window=test_w.edge_window(), window_ns=test_w.window_ns,
        n_seeds=args.seeds, edge_q=args.edge_q, hub_degree=args.hub_degree,
        gap_hours=None if args.gap_hours <= 0 else args.gap_hours, rank_by=args.rank_by,
    )
    multi = [i for i in incidents if len(i.members) > 1]
    timelines = {i.rank: story.timeline(i, edges, nodes, events, mask=test_mask) for i in multi}
    report = story.render(incidents, timelines, nodes)
    (run / f"{args.name}.md").write_text(report, encoding="utf-8")

    malicious = label_nodes(nodes, edges, load_attacks(args.labels))
    j = story.judge(incidents, malicious)
    j.to_csv(run / f"{args.name}_judged.csv", index=False)
    data = story.to_json(incidents, timelines, nodes, events,
                         attack_of=dict(zip(malicious["idx"], malicious["attack"])))
    (run / f"{args.name}.json").write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(multi)} incidents + {len(incidents) - len(multi)} single-node alerts "
          f"from the top {args.seeds} alerts")
    print("\nincidents vs ground truth (evaluation only):")
    print(j[j["nodes"] > 1].to_string(index=False))
    single_hits = j[(j["nodes"] == 1) & (j["attack_nodes"] > 0)]
    print(f"\nsingle-node alerts that are attack nodes: {len(single_hits)}")
    print(f"\nwrote {run / (args.name + '.md')} ({time.time() - t0:.0f}s)")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    from .dashboard import build_html

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "dashboard.html"
    out.write_text(build_html(run, args.name), encoding="utf-8")
    print(f"wrote {out} - open it in any browser (no server, works offline)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="attacktrail", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="turn DARPA TC CDM JSON files into a provenance graph")
    p.add_argument("inputs", nargs="+", help="CDM JSON files or glob patterns")
    p.add_argument("-o", "--out", required=True, help="output folder for the graph")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("explore", help="summarise raw CDM JSON files (kinds, events, time span)")
    p.add_argument("inputs", nargs="+", help="CDM JSON files or glob patterns")
    p.add_argument("-n", "--limit", type=int, default=None, help="only read the first N records")
    p.add_argument("--top", type=int, default=15, help="how many top entries to list")
    p.set_defaults(func=cmd_explore)

    p = sub.add_parser("baseline", help="run and score the rarity baseline on a saved graph")
    p.add_argument("graph", help="graph folder written by `ingest`")
    p.add_argument("--labels", required=True, help="attack indicator file, e.g. labels/*.toml")
    p.add_argument("--train-until", default="2018-04-06T00:00:00Z",
                   help="learn 'normal' only from activity before this UTC time")
    p.add_argument("--top-k", type=int, default=3, help="node score = mean of top-k edges")
    p.add_argument("--version", type=int, choices=(1, 2), default=1,
                   help="baseline variant (see baseline.py); v1 is the stronger one")
    p.add_argument("--save-top", type=int, default=200, help="alerts to save for inspection")
    p.add_argument("-o", "--out", default="runs/baseline", help="where to save results")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("gnn", help="train the GNN on the clean period, score the rest")
    p.add_argument("graph", help="graph folder written by `ingest`")
    p.add_argument("--labels", required=True, help="attack indicator file (scoring only)")
    p.add_argument("--train-until", default="2018-04-06T00:00:00Z",
                   help="learn 'normal' only from activity before this UTC time")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--top-k", type=int, default=3, help="node score = mean of top-k edges")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    p.add_argument("--save-top", type=int, default=200)
    p.add_argument("-o", "--out", default="runs/gnn")
    p.set_defaults(func=cmd_gnn)

    p = sub.add_parser("story", help="group a trained GNN's alerts into attack stories")
    p.add_argument("graph", help="graph folder written by `ingest`")
    p.add_argument("--run", default="runs/gnn", help="folder with model.pt from `gnn`")
    p.add_argument("--labels", required=True, help="attack indicator file (evaluation only)")
    p.add_argument("--seeds", type=int, default=100, help="top alerts to build stories from")
    p.add_argument("--edge-q", type=float, default=0.999,
                   help="edges above this quantile of surprise count as suspicious")
    p.add_argument("--hub-degree", type=int, default=500,
                   help="nodes with more distinct neighbours than this never link incidents")
    p.add_argument("--gap-hours", type=float, default=0,
                   help="split stories at quiet gaps longer than this, e.g. 2 (0 = never)")
    p.add_argument("--rank-by", choices=("max", "sum"), default="max",
                   help="rank incidents by their strongest alert (max) or total (sum)")
    p.add_argument("--name", default="stories", help="output file name prefix")
    p.set_defaults(func=cmd_story)

    p = sub.add_parser("dashboard", help="write a self-contained HTML dashboard for a run")
    p.add_argument("run", nargs="?", default="runs/gnn", help="run folder from `gnn` + `story`")
    p.add_argument("--name", default="stories", help="which story files to show")
    p.add_argument("-o", "--out", help="output file (default: <run>/dashboard.html)")
    p.set_defaults(func=cmd_dashboard)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
