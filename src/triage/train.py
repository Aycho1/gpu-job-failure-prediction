"""Rolling-origin backtest, model choice, then one look at the September holdout.

    June, July, August  -> choose the configuration
    September           -> reported once, with the chosen configuration only

A training set for cutoff T holds jobs that had *finished* before T. Filtering on submit time
instead would train on outcomes nobody knew yet.
"""

import argparse
import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from triage import models
from triage.evaluate import bootstrap_diff, bursts, score
from triage.features import FEATURES

log = logging.getLogger(__name__)
MONTHS = {"2020-06": "2020-07", "2020-07": "2020-08", "2020-08": "2020-09", "2020-09": "2020-10"}
SELECT, HOLDOUT = ["2020-06", "2020-07", "2020-08"], "2020-09"
OUT = Path("reports")


def ts(month: str) -> int:
    return int(pd.Timestamp(month + "-01").timestamp())


def train_rows(df, month):
    return df[df.end_ts < ts(month)]


def test_rows(df, month):
    return bursts(df[(df.submit_ts >= ts(month)) & (df.submit_ts < ts(MONTHS[month]))])


def baselines(train, test) -> dict:
    return {
        "constant": np.full(len(test), train.y.mean()),
        "last_outcome": models.last_outcome(test),
        "recent_rate": models.recent_rate(test),
        "logistic": models.Logistic().fit(train).predict(test),
    }


def record(rows, month, name, metrics):
    rows.append({"month": month, "model": name, **metrics})
    with mlflow.start_run(run_name=f"{name}-{month}"):
        mlflow.log_params({"model": name, "test_month": month})
        mlflow.log_metrics({k: v for k, v in metrics.items() if np.isfinite(v)})
    log.info("%s %-14s pr_auc=%.3f recall@10%%=%.3f", month, name, metrics["pr_auc"],
             metrics["recall_at_budget"])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/helios.parquet")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("gpu-job-triage")
    df = pd.read_parquet(args.data)
    OUT.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    rows, boosters = [], {}
    for month in SELECT:
        train, test = train_rows(df, month), test_rows(df, month)
        for name, p in baselines(train, test).items():
            record(rows, month, name, score(test, p))
        for config in models.CONFIGS:
            boosters[month, config] = models.fit_lgbm(train, config)
            p = boosters[month, config].predict(test[FEATURES])
            record(rows, month, f"lgbm_{config}", score(test, p))

    res = pd.DataFrame(rows)
    mean = res[res.model.str.startswith("lgbm")].groupby("model").pr_auc.mean()
    chosen = mean.idxmax().removeprefix("lgbm_")
    log.info("chosen on Jun-Aug mean PR-AUC: %s\n%s", chosen, mean.round(4).to_string())

    # ---- holdout ----
    train, test = train_rows(df, HOLDOUT), test_rows(df, HOLDOUT)
    preds = baselines(train, test)
    final = models.fit_lgbm(train, chosen)
    preds["lgbm"] = final.predict(test[FEATURES])
    for name, p in preds.items():
        record(rows, HOLDOUT, name, score(test, p))
    y = test["y"].to_numpy()

    best_base = max(
        ("last_outcome", "recent_rate", "logistic"), key=lambda k: score(test, preds[k])["pr_auc"]
    )
    ci = {
        f"{m}_vs_{b}": bootstrap_diff(test, preds["lgbm"], preds[b], m)
        for m in ("pr_auc", "recall_at_budget")
        for b in dict.fromkeys(("recent_rate", best_base))
    }

    segments = {
        "last job failed": test.u_last_y == 1,
        "last job did not fail": test.u_last_y == 0,
        "user has under 20 finished jobs": test.u_n < 20,
        "first time this job shape is used": test.p_n == 0,
        "8 or more GPUs": test.gpus >= 8,
        **{f"cluster {c}": test.cluster == c for c in sorted(test.cluster.unique())},
    }
    seg = []
    for name, mask in segments.items():
        m = mask.to_numpy()
        if 0 < y[m].mean() < 1:
            a, b = score(test[m], preds["lgbm"][m]), score(test[m], preds[best_base][m])
            seg.append({"segment": name, "n": a["n"], "failure_rate": a["failure_rate"],
                        "pr_auc_lgbm": a["pr_auc"], f"pr_auc_{best_base}": b["pr_auc"]})  # fmt: skip

    # ---- does retraining matter? older models, same September test ----
    decay = [
        {"trained_before": m, **score(test, boosters[m, chosen].predict(test[FEATURES]))}
        for m in SELECT
    ] + [{"trained_before": HOLDOUT, **score(test, preds["lgbm"])}]

    gain = pd.Series(final.feature_importance("gain"), FEATURES)
    gain = (gain / gain.sum()).sort_values(ascending=False)

    final.save_model("models/model.txt")
    test.assign(p=preds["lgbm"])[["jid", "cluster", "user_id", "submit_ts", "end_ts", "y", "p"]] \
        .to_parquet("data/september_scores.parquet", index=False)  # fmt: skip
    bursts(train).sample(50_000, random_state=0)[FEATURES].to_parquet(
        "data/reference.parquet", index=False
    )
    pd.DataFrame(rows).to_csv(OUT / "backtest.csv", index=False)
    pd.DataFrame(seg).to_csv(OUT / "segments.csv", index=False)
    pd.DataFrame(decay).to_csv(OUT / "decay.csv", index=False)
    gain.rename("gain_share").to_csv(OUT / "importance.csv", index_label="feature")
    threshold = float(np.quantile(preds["lgbm"], 0.9))
    (OUT / "summary.json").write_text(json.dumps(
        {"chosen": chosen, "best_baseline": best_base, "train_rows": len(train),
         "holdout": {k: score(test, p) for k, p in preds.items()}, "intervals": ci,
         "september_top_decile_score": threshold}, indent=2))  # fmt: skip


if __name__ == "__main__":
    main()
