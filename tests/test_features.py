import duckdb
import pandas as pd
import pytest

from triage.data import validate
from triage.features import FEATURES, build
from triage.online import OnlineStore


def replay(jobs):
    store, out = OnlineStore(), []
    for j in jobs.to_dict("records"):
        out.append(store.features(j))
        store.submit(j)
        store.finish(j)  # queued now, visible only once the clock passes end_ts
    return pd.DataFrame(out)[FEATURES].astype("float32")


def test_online_store_matches_sql(jobs, features):
    pd.testing.assert_frame_equal(replay(jobs), features[FEATURES], check_exact=True)


def test_counts_match_brute_force(jobs, features):
    for i in range(0, len(jobs), 97):
        j = jobs.iloc[i]
        mine = jobs[(jobs.cluster == j.cluster) & (jobs.user_id == j.user_id)]
        done = mine[mine.end_ts < j.submit_ts]
        f = features.iloc[i]
        assert f.u_n == len(done)
        assert f.u_f == done.y.sum()
        assert f.u_n_24h == (done.end_ts >= j.submit_ts - 86400).sum()
        assert f.s_n == (mine.submit_ts < j.submit_ts).sum()


def test_future_cannot_change_a_feature(jobs, features):
    """Flip every outcome that was unknown at a cut-off; earlier rows must not move."""
    cut = int(jobs.submit_ts.quantile(0.6))
    changed = jobs.copy()
    late = changed.end_ts >= cut
    changed.loc[late, "y"] = 1 - changed.loc[late, "y"]
    con = duckdb.connect()
    con.register("src", changed)
    con.execute("CREATE TABLE jobs AS SELECT * FROM src")
    before = jobs.submit_ts <= cut
    pd.testing.assert_frame_equal(
        build(con)[before.values][FEATURES], features[before.values][FEATURES]
    )


def test_store_refuses_to_go_back_in_time(jobs):
    store = OnlineStore()
    store.features(jobs.iloc[100].to_dict())
    with pytest.raises(ValueError):
        store.features(jobs.iloc[0].to_dict())


def test_validate_rejects_bad_times(jobs):
    con = duckdb.connect()
    con.register("src", jobs.assign(end_ts=jobs.start_ts - 1))
    con.execute("CREATE TABLE jobs AS SELECT * FROM src")
    with pytest.raises(ValueError, match="out-of-order"):
        validate(con)
