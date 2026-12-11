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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
