import duckdb
import numpy as np
import pandas as pd
import pytest

from triage.features import build


@pytest.fixture(scope="session")
def jobs() -> pd.DataFrame:
    """A dense synthetic trace: few users and coarse times, so ties and overlaps are common."""
    rng = np.random.default_rng(7)
    n = 3000
    submit = 1_590_000_000 + np.sort(rng.integers(0, 4 * 86400, n) // 20 * 20)
    start = submit + rng.choice([0, 0, 20, 4000], n)
    y = rng.random(n) < 0.3
    state = np.where(y, "FAILED", rng.choice(["COMPLETED", "CANCELLED"], n))
    return pd.DataFrame({
        "jid": np.arange(n), "cluster": rng.choice(["A", "B"], n),
        "user_id": rng.choice(list("uvwxyz"), n), "vc": rng.choice(["v1", "v2"], n),
        "gpus": rng.choice([1, 8], n), "cpus": rng.choice([4, 16], n), "nodes": 1,
        "submit_ts": submit, "start_ts": start,
        "end_ts": start + rng.choice([0, 20, 60, 900, 90_000], n),
        "state": state, "y": y.astype(int),
    })  # fmt: skip


@pytest.fixture(scope="session")
def features(jobs) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("src", jobs)
    con.execute("CREATE TABLE jobs AS SELECT * FROM src")
    return build(con)
