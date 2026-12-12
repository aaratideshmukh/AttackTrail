"""Node features for the GNN: a bag of hashed tokens per node.

Each node becomes a handful of tokens describing what it is, never whether it is
malicious:

    process  ->  kind:process, proc:nginx
    file     ->  kind:file, dir:/usr, dir:/usr/share, dir:/usr/share/man, ext:.gz,
                 file:/usr/share/man/man#/cu.#.gz   (digits generalised, like the baseline)
    netflow  ->  kind:netflow, ip16:81.49, ip24:81.49.200, rport:80, lport:eph, net:external
    other    ->  kind:other, other:UnnamedPipeObject

Tokens are hashed (crc32) into a fixed number of buckets, so new names seen at test time
still map to a bucket. The model turns each bag into a vector with an EmbeddingBag.
Stored as CSR arrays: tokens of node i are ids[offsets[i]:offsets[i+1]].
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .baseline import _NUMBERY
from .cdm import NODE_FILE, NODE_NETFLOW, NODE_PROCESS

N_BUCKETS = 2**16
_PRIVATE = ("10.", "127.", "192.168.", "128.55.")  # 128.55.x.x is the TC exercise network


def _port(p: str) -> str:
    return p if p.isdigit() and int(p) < 1024 else "eph"


def node_tokens(kind: str, label: str) -> list[str]:
    toks = [f"kind:{kind}"]
    if kind == NODE_PROCESS:
        toks.append(f"proc:{_NUMBERY.sub('#', label) if label else '?'}")
    elif kind == NODE_FILE:
        if not label:
            return toks + ["file:?"]
        gen = _NUMBERY.sub("#", label)
        parts = [p for p in gen.split("/") if p]
        for depth in range(1, min(len(parts), 4)):
            toks.append("dir:/" + "/".join(parts[:depth]))
        base = parts[-1] if parts else gen
        if "." in base:
            toks.append("ext:" + base[base.rfind("."):])
        toks.append(f"file:{gen}")
    elif kind == NODE_NETFLOW:
        local, _, remote = label.partition("->")
        rip, _, rport = remote.strip().rpartition(":")
        _, _, lport = local.strip().rpartition(":")
        octets = rip.split(".")
        if len(octets) == 4:
            toks += [f"ip16:{'.'.join(octets[:2])}", f"ip24:{'.'.join(octets[:3])}"]
        toks += [f"rport:{_port(rport)}", f"lport:{_port(lport)}",
                 "net:internal" if rip.startswith(_PRIVATE) else "net:external"]
    else:
        toks.append(f"other:{label or '?'}")
    return toks


def _bucket(tok: str, n_buckets: int) -> int:
    return zlib.crc32(tok.encode()) % n_buckets


def build_features(nodes: pd.DataFrame, n_buckets: int = N_BUCKETS):
    """Return (ids, offsets) CSR arrays of hashed token ids for every node."""
    cache: dict[str, int] = {}
    ids: list[int] = []
    offsets = np.zeros(len(nodes) + 1, dtype=np.int64)
    for i, (kind, label) in enumerate(zip(nodes["kind"], nodes["label"])):
        for tok in node_tokens(kind, label):
            b = cache.get(tok)
            if b is None:
                b = cache[tok] = _bucket(tok, n_buckets)
            ids.append(b)
        offsets[i + 1] = len(ids)
    return np.asarray(ids, dtype=np.int64), offsets


def gather(ids: np.ndarray, offsets: np.ndarray, rows: np.ndarray):
    """CSR slice for a subset of nodes: (flat ids, per-row offsets) for an EmbeddingBag."""
    starts, ends = offsets[rows], offsets[rows + 1]
    lens = ends - starts
    out_offsets = np.zeros(len(rows), dtype=np.int64)
    np.cumsum(lens[:-1], out=out_offsets[1:])
    # positions start_i, start_i+1, ..., end_i-1 for every row, vectorised
    pos = np.repeat(starts - out_offsets, lens) + np.arange(lens.sum())
    return ids[pos], out_offsets
