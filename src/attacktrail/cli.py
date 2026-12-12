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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
