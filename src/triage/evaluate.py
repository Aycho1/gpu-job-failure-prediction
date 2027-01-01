"""Metrics. The unit of evaluation is a *burst*, not a job.

About a quarter of jobs are submitted by the same user in the same second (array jobs). A
pre-flight check would run once for the whole burst, and counting it hundreds of times lets
one heavy user decide the score. So each burst is one row, labelled by its first job.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

BUDGET = 0.10  # share of bursts the cluster can afford to pre-flight
QUICK = 300  # a failure within 5 minutes is one a short pre-flight run could reproduce
BURST = ["cluster", "user_id", "submit_ts", "gpus", "cpus", "nodes"]


def bursts(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("jid").drop_duplicates(BURST)


def flag(p: np.ndarray, budget: float = BUDGET) -> np.ndarray:
    """Flag exactly the top share. Ties are broken by a fixed shuffle, not by row order."""
    k = max(1, int(round(budget * len(p))))
    tie = np.random.default_rng(0).random(len(p))
    out = np.zeros(len(p), dtype=bool)
    out[np.lexsort((tie, -p))[:k]] = True
    return out


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    order = np.argsort(p, kind="stable")
    parts = np.array_split(order, bins)
    return float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in parts if len(i)) / len(y))


def score(df: pd.DataFrame, p: np.ndarray) -> dict:
    y = df["y"].to_numpy()
    hit = flag(p)
    quick = (y == 1) & ((df["end_ts"] - df["start_ts"]).to_numpy() <= QUICK)
    wait = (df["start_ts"] - df["submit_ts"]).to_numpy() * quick
    return {
        "n": len(y),
        "failure_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
        "precision_at_budget": float(y[hit].mean()),
        "recall_at_budget": float(y[hit].sum() / y.sum()),
        "queue_hours_before_quick_failure": float(wait.sum() / 3600),
        "share_of_those_hours_flagged": float(wait[hit].sum() / max(wait.sum(), 1)),
    }


def bootstrap_diff(df, p_new, p_old, metric="pr_auc", rounds=200, seed=0) -> dict:
    """95% interval for metric(new) - metric(old), resampling whole users.

    Jobs from one user are strongly correlated, so resampling jobs would give an interval that
    is far too narrow.
    """
    fn = {
        "pr_auc": average_precision_score,
        "recall_at_budget": lambda y, p: y[flag(p)].sum() / y.sum(),
    }[metric]
    y = df["y"].to_numpy()
    groups = list(df.groupby(["cluster", "user_id"]).indices.values())
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(rounds):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        diffs.append(fn(y[idx], p_new[idx]) - fn(y[idx], p_old[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(fn(y, p_new) - fn(y, p_old)), "lo": float(lo), "hi": float(hi)}
