"""Command line entry point: `attacktrail <command> ...`."""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from .graph import ProvenanceGraph


def cmd_ingest(args: argparse.Namespace) -> int:
    # glob.glob (unlike Path.glob) accepts absolute patterns such as C:\data\*.json
    files = [Path(p) for pattern in args.inputs for p in sorted(glob.glob(pattern))] or [
        Path(p) for p in args.inputs
    ]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print(f"Not found: {', '.join(missing)}", file=sys.stderr)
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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
