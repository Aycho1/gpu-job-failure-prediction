"""Turn raw point-in-time counts into model inputs.

Raw counts have two producers: `sql/features.sql` (offline, whole trace) and
`online.OnlineStore` (one job at a time). Both feed `derive`, so the maths is written once.
"""

from importlib.resources import files

import duckdb
import numpy as np
import pandas as pd

RAW = [
    "gpus", "cpus", "nodes",
    "u_n", "u_f", "u_k", "u_last5_f", "u_last_y", "u_last_c", "u_last_dur", "u_since_end",
    "u_n_1h", "u_f_1h", "u_n_24h", "u_f_24h",
    "s_n", "s_n_10m", "s_since",
    "p_n", "p_f", "p_last_y",
    "v_n_24h", "v_f_24h", "c_n_1h", "c_f_1h",
]  # fmt: skip

DERIVED = [
    "cpus_per_gpu", "gpus_per_node", "hour", "dow",
    "u_rate", "u_cancel_rate", "u_rate_1h", "u_rate_24h", "u_last5_rate", "u_open",
    "p_rate", "v_rate_24h", "c_rate_1h",
]  # fmt: skip

FEATURES = RAW + DERIVED

# Rates are shrunk toward a fixed prior so that "1 failure in 1 job" is not read as 100%.
# 0.15 is a round number near the April-May failure rate; it is not tuned.
PRIOR, STRENGTH = 0.15, 5.0


def _rate(fails, total):
    return (fails + PRIOR * STRENGTH) / (total + STRENGTH)


def derive(raw: dict, submit_ts) -> dict:
    """Works on scalars (online) and on numpy arrays (offline)."""
    out = {k: raw[k] for k in RAW}
    out["cpus_per_gpu"] = raw["cpus"] / raw["gpus"]
    out["gpus_per_node"] = raw["gpus"] / np.maximum(raw["nodes"], 1)
    out["hour"] = submit_ts // 3600 % 24
    out["dow"] = (submit_ts // 86400 + 3) % 7  # 1970-01-01 was a Thursday; Monday = 0
    out["u_rate"] = _rate(raw["u_f"], raw["u_n"])
    out["u_cancel_rate"] = _rate(raw["u_k"], raw["u_n"])
    out["u_rate_1h"] = _rate(raw["u_f_1h"], raw["u_n_1h"])
    out["u_rate_24h"] = _rate(raw["u_f_24h"], raw["u_n_24h"])
    out["u_last5_rate"] = _rate(raw["u_last5_f"], np.minimum(raw["u_n"], 5))
    out["u_open"] = raw["s_n"] - raw["u_n"]  # submitted but not finished
    out["p_rate"] = _rate(raw["p_f"], raw["p_n"])
    out["v_rate_24h"] = _rate(raw["v_f_24h"], raw["v_n_24h"])
    out["c_rate_1h"] = _rate(raw["c_f_1h"], raw["c_n_1h"])
    return out


def read_sql(name: str) -> str:
    return files("triage").joinpath("sql", name).read_text()


def build(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Expects a `jobs` table; returns ids, label and every model feature."""
    con.execute(read_sql("features.sql"))
    df = con.sql("SELECT * FROM features ORDER BY jid").df()
    raw = {k: df[k].to_numpy() for k in RAW}
    full = derive(raw, df["submit_ts"].to_numpy())
    for k in DERIVED:
        df[k] = full[k]
    df[FEATURES] = df[FEATURES].astype("float32")
    return df
