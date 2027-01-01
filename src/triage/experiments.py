"""Three side questions, each run on its own:

python -m triage.experiments policy    which waiting jobs should be pre-flighted?
python -m triage.experiments leakage   what does careless history do to the score?
python -m triage.experiments transfer  does the model work on a different cluster, in 2023?
"""

import argparse
import json
import logging
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from triage import models
from triage.evaluate import QUICK, flag, score
from triage.features import FEATURES, build
from triage.train import HOLDOUT, OUT, SELECT, baselines, test_rows, train_rows

log = logging.getLogger(__name__)
PATIENCE = 600  # a job is considered for pre-flight once it has queued this long
COLS = ["jid", "cluster", "user_id", "submit_ts", "start_ts", "end_ts", "y", *FEATURES]


def waiting(test: pd.DataFrame) -> pd.DataFrame:
    return test[test.start_ts - test.submit_ts > PATIENCE]


def policy(df, months, threads=4) -> pd.DataFrame:
    """Share of avoidable waiting caught when a fraction of queued bursts can be pre-flighted.

    Avoidable waiting = time spent queued after PATIENCE by jobs that then failed within QUICK
    seconds of starting. The user could have had that error message hours earlier.
    """
    rows = []
    for month in months:
        train, w = train_rows(df, month), waiting(test_rows(df, month))
        quick = ((w.y == 1) & (w.end_ts - w.start_ts <= QUICK)).to_numpy()
        hours = (w.start_ts - w.submit_ts - PATIENCE).to_numpy() / 3600 * quick
        ranks = baselines(train, w)
        ranks["random"] = ranks.pop("constant")
        ranks["lgbm"] = models.fit_lgbm(train, "large", threads=threads).predict(w[FEATURES])
        train_q = train.assign(y=(train.y == 1) & (train.end_ts - train.start_ts <= QUICK))
        ranks["lgbm_quick"] = models.fit_lgbm(train_q, "large", threads=threads).predict(
            w[FEATURES]
        )
        for name, p in ranks.items():
            for budget in (0.1, 0.2, 0.3):
                hit = flag(p, budget)
                rows.append(dict(month=month, rank_by=name, budget=budget, queued=len(w),
                                 quick_failures=int(quick.sum()), avoidable_hours=hours.sum(),
                                 share_hours_caught=hours[hit].sum() / hours.sum(),
                                 share_quick_failures_caught=quick[hit].sum() / quick.sum(),
                                 precision=quick[hit].mean()))  # fmt: skip
    return pd.DataFrame(rows)


def freeze_policy(df, threads=4) -> dict:
    """Fix the model and threshold using data before September, then score September once."""

    def fit(month):
        train = train_rows(df, month)
        y = (train.y == 1) & (train.end_ts - train.start_ts <= QUICK)
        return models.fit_lgbm(train.assign(y=y), "large", threads=threads)

    august = waiting(test_rows(df, "2020-08"))
    threshold = float(np.quantile(fit("2020-08").predict(august[FEATURES]), 0.8))
    model, w = fit(HOLDOUT), waiting(test_rows(df, HOLDOUT))
    model.save_model("models/quick.txt")
    p = model.predict(w[FEATURES])
    logit = models.Logistic().fit(train_rows(df, HOLDOUT)).predict(w)
    quick = ((w.y == 1) & (w.end_ts - w.start_ts <= QUICK)).to_numpy()
    hours = (w.start_ts - w.submit_ts - PATIENCE).to_numpy() / 3600 * quick
    hit = p >= threshold

    # interval: resample users, because one user's jobs succeed or fail together
    groups = list(w.groupby(["cluster", "user_id"]).indices.values())
    rng, caught, versus = np.random.default_rng(0), [], []
    for _ in range(500):
        i = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        caught.append(hours[i][hit[i]].sum() / hours[i].sum())
        a, b = flag(p[i], 0.2), flag(logit[i], 0.2)
        versus.append((hours[i][a].sum() - hours[i][b].sum()) / hours[i].sum())
    Path("models/threshold.json").write_text(json.dumps({"p_quick_failure": threshold}))
    return {
        "threshold_from_august": threshold, "queued_bursts": len(w), "users": len(groups),
        "share_flagged": float(hit.mean()), "precision": float(quick[hit].mean()),
        "base_rate": float(quick.mean()), "avoidable_hours": float(hours.sum()),
        "share_hours_caught": float(hours[hit].sum() / hours.sum()),
        "share_hours_caught_95": np.percentile(caught, [2.5, 97.5]).tolist(),
        "minus_logistic_at_20pct_95": np.percentile(versus, [2.5, 97.5]).tolist(),
    }  # fmt: skip


def leakage(df, threads=4) -> dict:
    """Rebuild history in submission order, as if each job's outcome were known at once."""
    con = duckdb.connect()
    con.register("clean", df)
    con.execute("""CREATE TABLE jobs AS
        SELECT jid, cluster, user_id, vc, gpus::INT AS gpus, cpus::INT AS cpus, nodes::INT AS nodes,
               submit_ts, submit_ts AS start_ts, submit_ts AS end_ts, state, y FROM clean""")
    leaky = build(con)
    leaky["end_ts"], leaky["start_ts"] = df.end_ts.to_numpy(), df.start_ts.to_numpy()
    month = "2020-08"
    honest_test, leaky_test = test_rows(df, month), test_rows(leaky, month)
    honest = models.fit_lgbm(train_rows(df, month), "small", threads=threads)
    careless = models.fit_lgbm(train_rows(leaky, month), "small", threads=threads)
    return {
        "honest model": score(honest_test, honest.predict(honest_test[FEATURES])),
        "careless model, as its author would report it": score(
            leaky_test, careless.predict(leaky_test[FEATURES])),
        "careless model, with the history a live system really has": score(
            honest_test, careless.predict(honest_test[FEATURES])),
    }  # fmt: skip


def transfer(df, threads=4) -> dict:
    """Kalos: another company, three years later, LLM workloads. First half trains, second tests."""
    kalos = pd.read_parquet("data/kalos.parquet")
    cut = int(kalos.submit_ts.median())
    train, test = kalos[kalos.end_ts < cut], kalos[kalos.submit_ts >= cut]
    preds = baselines(train, test)
    preds["helios_model_unchanged"] = lgb.Booster(model_file="models/model.txt").predict(
        test[FEATURES]
    )
    local = models.fit_lgbm(train, "small", rounds=100, threads=threads)
    preds["trained_on_kalos"] = local.predict(test[FEATURES])
    return {"users_in_test": int(test.user_id.nunique()),
            **{k: score(test.reset_index(drop=True), np.asarray(p)) for k, p in preds.items()}}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["policy", "leakage", "transfer"])
    ap.add_argument("--holdout", action="store_true", help="policy only: score September")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    df = pd.read_parquet("data/helios.parquet", columns=None if args.which == "leakage" else COLS)
    if args.which == "policy":
        months = [HOLDOUT] if args.holdout else SELECT
        res = policy(df, months, args.threads)
        res.to_csv(OUT / f"policy_{'holdout' if args.holdout else 'select'}.csv", index=False)
        print(res[res.budget == 0.2].round(3).to_string(index=False))
        if args.holdout:
            frozen = freeze_policy(df, args.threads)
            (OUT / "policy_frozen.json").write_text(json.dumps(frozen, indent=2))
            print(json.dumps(frozen, indent=1))
    else:
        res = {"leakage": leakage, "transfer": transfer}[args.which](df, args.threads)
        (OUT / f"{args.which}.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
