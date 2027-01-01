import pytest
from fastapi.testclient import TestClient

from triage.api import create_app
from triage.models import fit_lgbm

JOB = dict(job_id="a", cluster="A", user_id="u", vc="v", gpus=8, cpus=16, nodes=1, submit_ts=1000)


@pytest.fixture
def make(tmp_path, features):
    booster = fit_lgbm(features, rounds=5, threads=1)
    for name in ("model.txt", "quick.txt"):
        booster.save_model(tmp_path / name)
    return lambda: TestClient(create_app(tmp_path, 0.2, str(tmp_path / "e.sqlite")))


def test_submit_finish_and_errors(make):
    with make() as c:
        assert c.get("/health").json() == {"status": "ok"}
        r = c.post("/v1/jobs", json=JOB)
        assert r.status_code == 201 and 0 <= r.json()["p_failure"] <= 1
        assert c.post("/v1/jobs", json=JOB).status_code == 409
        assert c.post("/v1/jobs", json={**JOB, "job_id": "b", "gpus": 0}).status_code == 422
        end = dict(start_ts=1001, end_ts=1005, state="FAILED")
        assert c.post("/v1/jobs/zzz/finish", json=end).status_code == 404
        assert c.post("/v1/jobs/a/finish", json={**end, "end_ts": 1}).status_code == 422
        assert c.post("/v1/jobs/a/finish", json=end).status_code == 204
        assert c.post("/v1/jobs/a/finish", json=end).status_code == 409
        assert c.post("/v1/jobs", json={**JOB, "job_id": "old", "submit_ts": 5}).status_code == 409
        assert "triage_scored_total 1" in c.get("/metrics").text


def test_restart_restores_state(make):
    nxt = {**JOB, "job_id": "next", "submit_ts": 5000}
    with make() as c:
        c.post("/v1/jobs", json=JOB)
        c.post("/v1/jobs/a/finish", json=dict(start_ts=1001, end_ts=1005, state="FAILED"))
    with make() as c:
        store = c.app.state.svc.store
        x = store.features({**nxt, "jid": 99})
        assert (x["u_n"], x["u_f"], x["u_last_y"], x["u_open"]) == (1, 1, 1, 0)
        assert c.post("/v1/jobs", json=JOB).status_code == 409
