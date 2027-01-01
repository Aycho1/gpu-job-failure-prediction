"""Daily monitoring, run here on September as if it were live.

Input drift can be checked the same day. Performance cannot: a job's outcome is only known when
it ends, so each day is graded on jobs that had finished 24 hours after the day closed. Both are
reported because drift alone does not say whether the model got worse.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from triage.evaluate import bursts
from triage.features import FEATURES

DAY = 86400
WATCH = [
    "gpus",
    "cpus_per_gpu",
    "u_rate",
    "u_last5_rate",
    "p_rate",
    "u_n_24h",
    "u_open",
    "v_rate_24h",
]
PSI_RULE_OF_THUMB = 0.25
CALIBRATION_ALERT = 0.05  # |predicted rate - actual rate|


def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population stability index over the reference's quantile bins."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(edges, ref), minlength=len(edges) + 1) / len(ref)
    b = np.bincount(np.searchsorted(edges, new), minlength=len(edges) + 1) / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def normal_variation(august: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Largest daily PSI per feature in August. One day of a cluster never looks like the
    five-month average, so the usual 0.25 cut-off would fire constantly."""
    days = [d for _, d in bursts(august).groupby(august.submit_ts // DAY)]
    return {f: max(psi(ref[f].to_numpy(), d[f].to_numpy()) for d in days) for f in WATCH}


def daily(df: pd.DataFrame, ref: pd.DataFrame, model: lgb.Booster, limits: dict) -> pd.DataFrame:
    df = bursts(df)
    df = df.assign(p=model.predict(df[FEATURES]), day=df.submit_ts // DAY)
    rows = []
    for day, d in df.groupby("day"):
        shift = {f: psi(ref[f].to_numpy(), d[f].to_numpy()) for f in WATCH}
        worst = max(shift, key=lambda f: shift[f] / limits[f])
        known = d[d.end_ts < (day + 2) * DAY]
        gap = known.p.mean() - known.y.mean()
        rows.append({
            "day": pd.Timestamp(day * DAY, unit="s").date().isoformat(), "bursts": len(d),
            "outcomes_known": len(known) / len(d), "worst_feature": worst, "worst_psi": shift[worst],
            "rule_of_thumb_alert": max(shift.values()) > PSI_RULE_OF_THUMB,
            "roc_auc": roc_auc_score(known.y, known.p), "calibration_gap": gap,
            "drift_alert": shift[worst] > limits[worst], "performance_alert": abs(gap) > CALIBRATION_ALERT,
        })  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet("data/helios.parquet")
    ref = pd.read_parquet("data/reference.parquet")
    aug, sep = (pd.Timestamp(d).timestamp() for d in ("2020-08-01", "2020-09-01"))
    limits = normal_variation(df[(df.submit_ts >= aug) & (df.submit_ts < sep)], ref)
    out = daily(df[df.submit_ts >= sep], ref, lgb.Booster(model_file="models/model.txt"), limits)
    out.to_csv("reports/monitoring.csv", index=False)
    summary = {
        "days": len(out),
        "rule_of_thumb_alert_days": int(out.rule_of_thumb_alert.sum()),
        "drift_alert_days": int(out.drift_alert.sum()),
        "performance_alert_days": int(out.performance_alert.sum()),
        "both": int((out.drift_alert & out.performance_alert).sum()),
        "median_roc_auc": float(out.roc_auc.median()),
        "min_roc_auc": float(out.roc_auc.min()),
        "median_share_of_outcomes_known_after_24h": float(out.outcomes_known.median()),
    }
    Path("reports/monitoring.json").write_text(json.dumps(summary, indent=2))
    print(out.round(3).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
