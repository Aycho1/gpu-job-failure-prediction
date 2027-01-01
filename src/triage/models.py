"""Baselines first, then the model that has to beat them."""

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from triage.features import FEATURES

CONFIGS = {
    "small": dict(num_leaves=31, min_child_samples=200),
    "large": dict(num_leaves=127, min_child_samples=200),
    "user_balanced": dict(num_leaves=31, min_child_samples=200),
}
HEAVY = [f for f in FEATURES if f.split("_")[-1] in {"n", "f", "k", "dur", "end", "since"}] + [
    "gpus", "cpus", "nodes", "u_open", "s_n_10m",
    "u_n_1h", "u_f_1h", "u_n_24h", "u_f_24h", "v_n_24h", "v_f_24h", "c_n_1h", "c_f_1h",
]  # fmt: skip


def last_outcome(df):
    """What a person would do: distrust whoever failed last."""
    return df["u_last_y"].map({-1.0: 0.5, 0.0: 0.0, 1.0: 1.0}).to_numpy()


def recent_rate(df):
    """Smoothed failure rate over the user's last five finished jobs."""
    return df["u_last5_rate"].to_numpy(dtype=float)


class Logistic:
    def _x(self, df):
        x = df[FEATURES].astype("float64").copy()
        x[HEAVY] = np.log1p(x[HEAVY].clip(lower=0))
        for col in ("u_last_y", "p_last_y"):
            x[col + "_none"] = (x[col] == -1).astype(float)
            x[col] = (x[col] == 1).astype(float)
        return x

    def fit(self, df):
        # 300k rows is plenty for about 40 coefficients
        df = df.sample(min(len(df), 300_000), random_state=0)
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        self.pipe.fit(self._x(df), df["y"])
        return self

    def predict(self, df):
        return self.pipe.predict_proba(self._x(df))[:, 1]


def fit_lgbm(df, config="small", rounds=200, threads=4) -> lgb.Booster:
    """Cluster and VC ids are deliberately not features: the model must work on a new cluster."""
    weight = None
    if config == "user_balanced":
        n = df.groupby(["cluster", "user_id"])["y"].transform("size").to_numpy()
        weight = 1 / np.sqrt(n)
        weight = weight / weight.mean()
    params = dict(
        objective="binary", learning_rate=0.05, feature_fraction=0.7, bagging_fraction=0.7,
        bagging_freq=1, lambda_l2=5.0, seed=0, deterministic=True, force_row_wise=True,
        num_threads=threads, verbosity=-1, **CONFIGS[config],
    )  # fmt: skip
    data = lgb.Dataset(df[FEATURES], df["y"], weight=weight)
    return lgb.train(params, data, num_boost_round=rounds)
