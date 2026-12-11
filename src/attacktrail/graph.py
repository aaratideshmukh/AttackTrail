"""Build a compact provenance graph from the parsed CDM stream and save it to disk.

Output (in one folder):
    nodes.csv.gz   one row per node: idx, uuid, kind, label
    edges.npz      src, dst, event, ts arrays (src/dst are node indexes)
    events.txt     the event-type vocabulary, one per line (edges.npz stores indexes)

Indexes instead of UUID strings keep a graph with tens of millions of edges
small enough to fit in 16 GB of RAM and to load fast for training.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .cdm import NODE_OTHER, NODE_PROCESS, Edge, Node, ProcessName, parse


class ProvenanceGraph:
    def __init__(self) -> None:
        self.uuid_to_idx: dict[str, int] = {}
        self.kinds: list[str] = []
        self.labels: list[str] = []
        self.uuids: list[str] = []
        self.event_vocab: dict[str, int] = {}
        # array('q') stores plain 64-bit ints, far smaller than Python lists of ints
        self.src = array("q")
        self.dst = array("q")
        self.evt = array("q")
        self.ts = array("q")

    def _idx(self, uuid: str, kind: str = NODE_OTHER) -> int:
        idx = self.uuid_to_idx.get(uuid)
        if idx is None:
            idx = len(self.uuids)
            self.uuid_to_idx[uuid] = idx
            self.uuids.append(uuid)
            self.kinds.append(kind)
            self.labels.append("")
        return idx

    def add_node(self, node: Node) -> None:
        idx = self._idx(node.uuid, node.kind)
        self.kinds[idx] = node.kind  # the real record beats a placeholder from an earlier edge
        if node.label:
            self.labels[idx] = node.label

    def add_hint(self, uuid: str, label: str) -> None:
        idx = self._idx(uuid)
        if not self.labels[idx]:
            self.labels[idx] = label

    def set_process_name(self, name: ProcessName) -> None:
        idx = self._idx(name.uuid, NODE_PROCESS)
        self.labels[idx] = name.name  # latest exec wins
        if self.kinds[idx] == NODE_OTHER:  # first seen as a bare edge endpoint
            self.kinds[idx] = NODE_PROCESS

    def add_edge(self, edge: Edge) -> None:
        self.src.append(self._idx(edge.src))
        self.dst.append(self._idx(edge.dst))
        self.evt.append(self.event_vocab.setdefault(edge.event, len(self.event_vocab)))
        self.ts.append(edge.ts)

    @property
    def num_nodes(self) -> int:
        return len(self.uuids)

    @property
    def num_edges(self) -> int:
        return len(self.src)

    @classmethod
    def from_cdm(cls, paths: Iterable[str | Path], progress: bool = True) -> ProvenanceGraph:
        g = cls()
        for item in tqdm(parse(paths), desc="records", unit="rec", disable=not progress):
            if isinstance(item, Edge):
                g.add_edge(item)
            elif isinstance(item, Node):
                g.add_node(item)
            elif isinstance(item, ProcessName):
                g.set_process_name(item)
            else:
                g.add_hint(*item)
        return g

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"idx": range(self.num_nodes), "uuid": self.uuids, "kind": self.kinds,
             "label": self.labels}
        ).to_csv(out / "nodes.csv.gz", index=False)
        np.savez_compressed(
            out / "edges.npz",
            src=np.frombuffer(self.src, dtype=np.int64),
            dst=np.frombuffer(self.dst, dtype=np.int64),
            event=np.frombuffer(self.evt, dtype=np.int64),
            ts=np.frombuffer(self.ts, dtype=np.int64),
        )
        events = sorted(self.event_vocab, key=self.event_vocab.get)
        (out / "events.txt").write_text("\n".join(events) + "\n", encoding="utf-8")

    def summary(self) -> str:
        kinds = pd.Series(self.kinds).value_counts().to_dict() if self.kinds else {}
        return (
            f"{self.num_nodes:,} nodes {kinds}\n"
            f"{self.num_edges:,} edges across {len(self.event_vocab)} event types"
        )


def load(graph_dir: str | Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str]]:
    """Load a saved graph: (nodes table, edge arrays, event-type names)."""
    d = Path(graph_dir)
    nodes = pd.read_csv(d / "nodes.csv.gz", keep_default_na=False)
    with np.load(d / "edges.npz") as z:
        edges = {k: z[k] for k in z.files}
    events = (d / "events.txt").read_text(encoding="utf-8").split()
    return nodes, edges, events
