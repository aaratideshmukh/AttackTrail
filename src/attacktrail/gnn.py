"""Graph neural network detector: learn what actions are normal in context.

Design (fixed before looking at any GNN results):

* The graph is cut into 15-minute windows; repeated (src, dst, event) actions inside a
  window are merged (39M edges -> 14M).
* Self-supervised task: for every edge, predict its event type (READ, WRITE, EXECUTE,
  CONNECT, ...) from the two endpoints' embeddings. Embeddings come from hashed node
  tokens (features.py) passed through two GraphSAGE layers over that window's graph,
  so each node is seen together with its neighbourhood. The event type is never an
  input to the message passing, only the target.
* Trained ONLY on the clean period (before any attack); the last 20% of those windows
  are held out for early stopping. No attack labels are used anywhere in training.
* Anomaly score of an edge = cross-entropy of its true event type: high when the model
  finds that action surprising *for those two nodes in that context*. Node score = mean
  of its top-k edge scores, the same aggregation as the baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv

from .baseline import topk_node_scores
from .features import N_BUCKETS, gather

WINDOW_NS = 15 * 60 * 10**9


@dataclass
class Windows:
    """Deduplicated edges sorted by window; window i is rows bounds[i]:bounds[i+1]."""

    src: np.ndarray
    dst: np.ndarray
    event: np.ndarray
    bounds: np.ndarray
    number: np.ndarray  # window number of each window (ts // window_ns)
    window_ns: int = WINDOW_NS

    def __len__(self) -> int:
        return len(self.bounds) - 1

    def get(self, i: int):
        a, b = self.bounds[i], self.bounds[i + 1]
        return self.src[a:b], self.dst[a:b], self.event[a:b]

    def edge_window(self) -> np.ndarray:
        """Window number of every edge row (aligned with src/dst/event)."""
        return np.repeat(self.number, np.diff(self.bounds))


def make_windows(edges: dict, mask: np.ndarray, window_ns: int = WINDOW_NS) -> Windows:
    df = pd.DataFrame({
        "w": edges["ts"][mask] // window_ns,
        "s": edges["src"][mask], "d": edges["dst"][mask], "e": edges["event"][mask],
    }).drop_duplicates().sort_values(["w", "s", "d", "e"], kind="stable")
    w = df["w"].to_numpy()
    starts = np.flatnonzero(np.r_[True, w[1:] != w[:-1]]) if len(w) else np.empty(0, int)
    bounds = np.r_[starts, len(w)].astype(np.int64)
    return Windows(df["s"].to_numpy(), df["d"].to_numpy(), df["e"].to_numpy(), bounds,
                   w[starts].astype(np.int64), window_ns)


class EdgeTypeGNN(nn.Module):
    def __init__(self, n_events: int, dim: int = 64, n_buckets: int = N_BUCKETS,
                 seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)  # initial weights are part of a reproducible run
        self.emb = nn.EmbeddingBag(n_buckets, dim, mode="mean")
        self.conv1 = SAGEConv(dim, dim)
        self.conv2 = SAGEConv(dim, dim)
        self.dec = nn.Sequential(nn.Linear(4 * dim, dim), nn.ReLU(), nn.Linear(dim, n_events))

    def forward(self, tok, tok_off, edge_index, pairs):
        x = self.emb(tok, tok_off)
        und = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # messages both ways
        h = F.relu(self.conv1(x, und))
        h = self.conv2(h, und)
        z = torch.cat([x, h], dim=1)  # own identity + neighbourhood context
        return self.dec(torch.cat([z[pairs[0]], z[pairs[1]]], dim=1))  # direction matters


def _batch(window, ids, offsets):
    s, d, e = window
    local, inv = np.unique(np.concatenate([s, d]), return_inverse=True)
    ei = torch.from_numpy(inv.reshape(2, -1).astype(np.int64))
    tok, tok_off = gather(ids, offsets, local)
    return torch.from_numpy(tok), torch.from_numpy(tok_off), ei, torch.tensor(e)  # e: read-only view


def train(model: EdgeTypeGNN, windows: Windows, ids, offsets, epochs: int = 5,
          lr: float = 1e-3, val_frac: float = 0.2, seed: int = 0, log=print) -> dict:
    """Train on `windows` (chronological); the last `val_frac` are held out for early
    stopping. Returns the training history; the model keeps its best weights."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(len(windows) * val_frac)) if len(windows) > 1 else 0
    train_idx = np.arange(len(windows) - n_val)
    val_idx = np.arange(len(windows) - n_val, len(windows))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, history = float("inf"), None, []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_n = 0.0, 0
        for i in rng.permutation(train_idx):
            tok, off, ei, y = _batch(windows.get(i), ids, offsets)
            if len(y) == 0:
                continue
            loss = F.cross_entropy(model(tok, off, ei, ei), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss, tr_n = tr_loss + loss.item() * len(y), tr_n + len(y)
        val = _mean_loss(model, windows, val_idx, ids, offsets) if n_val else tr_loss / tr_n
        history.append({"epoch": epoch, "train_loss": tr_loss / max(tr_n, 1),
                        "val_loss": val, "seconds": time.time() - t0})
        log(f"epoch {epoch}: train loss {history[-1]['train_loss']:.4f}, "
            f"val loss {val:.4f} ({history[-1]['seconds']:.0f}s)")
        if val < best - 1e-4:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            log("validation loss stopped improving: early stop")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": history, "best_val_loss": best}


@torch.no_grad()
def _mean_loss(model, windows, idx, ids, offsets) -> float:
    model.eval()
    total, n = 0.0, 0
    for i in idx:
        tok, off, ei, y = _batch(windows.get(i), ids, offsets)
        if len(y):
            total += F.cross_entropy(model(tok, off, ei, ei), y, reduction="sum").item()
            n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def edge_scores(model: EdgeTypeGNN, windows: Windows, ids, offsets) -> np.ndarray:
    """Per-edge surprise (cross-entropy of the true event type), aligned with windows.src."""
    model.eval()
    out = np.empty(len(windows.src), dtype=np.float32)
    for i in range(len(windows)):
        tok, off, ei, y = _batch(windows.get(i), ids, offsets)
        if len(y):
            a, b = windows.bounds[i], windows.bounds[i + 1]
            out[a:b] = F.cross_entropy(model(tok, off, ei, ei), y, reduction="none").numpy()
    return out


def node_scores(model, windows: Windows, ids, offsets, top_k: int = 3) -> pd.Series:
    s = edge_scores(model, windows, ids, offsets)
    return topk_node_scores(windows.src, windows.dst, s, top_k)
