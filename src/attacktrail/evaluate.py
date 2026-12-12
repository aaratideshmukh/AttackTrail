"""Score a detector's node ranking against the ground-truth labels.

Setup: the detector learns only from a clean period before the first attack
(`train_until`), then ranks every node that is active afterwards. We report:

* ROC AUC:   chance a random attack node is ranked above a random benign one (0.5 = coin flip)
* Avg. precision (AP): area under precision-recall. With 0.002% attack nodes, a random
             ranking scores ~0.00002, so AP is the honest "is the top of the list clean?" number
* recall@K:  share of attack nodes inside the top K of the ranking
* per attack: rank of its highest-ranked node, i.e. how many alerts an analyst reads
             (top-down) before this attack shows up

Ties get their expected rank (middle of the tied block), never the luckiest one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class Report:
    n_candidates: int
    n_malicious: int
    roc_auc: float
    avg_precision: float
    recall_at: dict[int, float]
    per_attack: pd.DataFrame  # attack, nodes, best_rank, found_in_top_1000

    def __str__(self) -> str:
        lines = [
            (
                f"ranked {self.n_candidates:,} nodes active after the training period, "
                f"{self.n_malicious} of them attack nodes "
                f"(random-ranking AP would be {self.n_malicious / self.n_candidates:.6f})"
            ),
            f"ROC AUC            {self.roc_auc:.4f}",
            f"Average precision  {self.avg_precision:.4f}",
        ]
        lines += [f"recall@{k:<10,} {v:.1%}" for k, v in self.recall_at.items()]
        lines.append("\nper attack (rank of its first node in the alert list):")
        lines.append(self.per_attack.to_string(index=False))
        return "\n".join(lines)


def evaluate(
    scores: pd.Series,
    malicious: pd.DataFrame,
    candidates: np.ndarray,
    ks: tuple[int, ...] = (10, 100, 1_000, 10_000),
) -> Report:
    """`scores`: node idx -> suspicion. `malicious`: labels.label_nodes() output.
    `candidates`: node indexes eligible for ranking (active in the test period)."""
    cand = pd.Index(np.unique(candidates))
    s = scores.reindex(cand).fillna(scores.min() if len(scores) else 0.0)
    y = cand.isin(malicious["idx"]).astype(int)

    # Ties are common (e.g. every never-seen action can hit the same maximum score), and
    # the order inside a tie is arbitrary, so we never break ties in our favour: a node
    # tied with others gets its EXPECTED rank (middle of the tied block), and recall@K
    # counts the expected share of a tied block that falls inside the top K.
    lo = s.rank(method="min", ascending=False)  # first position of the tied block
    hi = s.rank(method="max", ascending=False)  # last position
    rank = (lo + hi) / 2

    def p_in_top(k: int, idx) -> np.ndarray:
        a, b = lo[idx].to_numpy(), hi[idx].to_numpy()
        return np.clip((k - a + 1) / (b - a + 1), 0.0, 1.0)

    bad = malicious[malicious["idx"].isin(cand)].copy()
    bad["rank"] = rank[bad["idx"]].to_numpy()
    per_attack = (
        bad.groupby("attack")
        .agg(nodes=("idx", "size"), best_rank=("rank", "min"), median_rank=("rank", "median"))
        .reset_index()
    )
    per_attack["attack"] = per_attack["attack"].str.slice(0, 40)

    return Report(
        n_candidates=len(cand),
        n_malicious=int(y.sum()),
        roc_auc=float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan"),
        avg_precision=float(average_precision_score(y, s)) if y.sum() else float("nan"),
        recall_at={k: float(p_in_top(k, bad["idx"]).mean()) if len(bad) else 0.0 for k in ks},
        per_attack=per_attack,
    )
