"""Scoring service. A scheduler hook posts each submission and each finish.

Every accepted event is appended to SQLite first, so a restart rebuilds the same state.
Run one process: feature state lives in memory (see "Limitations" in the README).
"""

import json
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from triage.features import FEATURES
from triage.online import OnlineStore

FAILED = {"FAILED", "TIMEOUT", "NODE_FAIL"}


class Submission(BaseModel):
    job_id: str = Field(min_length=1, max_length=64)
    cluster: str = Field(max_length=64)
    user_id: str = Field(max_length=64)
    vc: str = Field(max_length=64)
    gpus: int = Field(ge=1, le=100_000)
    cpus: int = Field(ge=0, le=1_000_000)
    nodes: int = Field(ge=1, le=10_000)
    submit_ts: int = Field(gt=0, description="epoch seconds")


class Finish(BaseModel):
    start_ts: int = Field(gt=0)
    end_ts: int = Field(gt=0)
    state: Literal["COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL"]


class Prediction(BaseModel):
    job_id: str
    p_failure: float
    p_quick_failure: float
    preflight_if_queued_10_min: bool


class Service:
    def __init__(self, models: Path, threshold: float, db: str):
        self.failure = lgb.Booster(model_file=str(models / "model.txt"))
        self.quick = lgb.Booster(model_file=str(models / "quick.txt"))
        self.threshold = threshold
        self.lock = threading.Lock()
        self.store, self.jobs, self.open = OnlineStore(), {}, set()
        self.scored = self.flagged = 0
        self.seconds: list[float] = []
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, kind TEXT, body TEXT)"
        )
        for kind, body in self.db.execute("SELECT kind, body FROM events ORDER BY id").fetchall():
            self._apply(kind, json.loads(body))

    def _apply(self, kind: str, e: dict):
        if kind == "submit":
            job = {**e, "jid": len(self.jobs)}
            x = self.store.features(job)
            self.store.submit(job)
            self.jobs[e["job_id"]] = job
            self.open.add(e["job_id"])
            return x
        job = self.jobs[e["job_id"]]
        self.store.finish({**job, **e, "y": int(e["state"] in FAILED)})
        self.open.discard(e["job_id"])

    def _log(self, kind: str, e: dict) -> None:
        with self.db:
            self.db.execute("INSERT INTO events (kind, body) VALUES (?, ?)", (kind, json.dumps(e)))

    def submit(self, s: Submission) -> Prediction:
        began = time.perf_counter()
        with self.lock:
            if s.job_id in self.jobs:
                raise HTTPException(409, "job_id already submitted")
            if s.submit_ts < self.store.clock:
                raise HTTPException(
                    409, f"submit_ts is older than the last one scored ({self.store.clock})"
                )
            self._log("submit", s.model_dump())
            x = self._apply("submit", s.model_dump())
            row = np.array([[x[f] for f in FEATURES]], dtype="float32")
            p = float(self.failure.predict(row, num_threads=1)[0])
            q = float(self.quick.predict(row, num_threads=1)[0])
            self.scored += 1
            self.flagged += q >= self.threshold
            self.seconds = (self.seconds + [time.perf_counter() - began])[-1000:]
        return Prediction(job_id=s.job_id, p_failure=p, p_quick_failure=q,
                          preflight_if_queued_10_min=q >= self.threshold)  # fmt: skip

    def finish(self, job_id: str, f: Finish) -> None:
        with self.lock:
            if job_id not in self.jobs:
                raise HTTPException(404, "unknown job_id")
            if job_id not in self.open:
                raise HTTPException(409, "job already finished")
            if not self.jobs[job_id]["submit_ts"] <= f.start_ts <= f.end_ts:
                raise HTTPException(422, "need submit_ts <= start_ts <= end_ts")
            if f.end_ts < self.store.clock:
                raise HTTPException(409, "finish arrived after a later submission was scored")
            e = {"job_id": job_id, **f.model_dump()}
            self._log("finish", e)
            self._apply("finish", e)


def create_app(models="models", threshold=None, db=None) -> FastAPI:
    @asynccontextmanager
    async def life(app: FastAPI):
        t = threshold
        if t is None:
            t = json.loads(Path(models, "threshold.json").read_text())["p_quick_failure"]
        app.state.svc = Service(Path(models), t, db or os.environ.get("TRIAGE_DB", "events.sqlite"))
        yield
        app.state.svc.db.close()

    app = FastAPI(title="GPU job triage", version="0.1.0", lifespan=life)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/jobs", response_model=Prediction, status_code=201)
    def submit(s: Submission):
        return app.state.svc.submit(s)

    @app.post("/v1/jobs/{job_id}/finish", status_code=204)
    def finish(job_id: str, f: Finish):
        app.state.svc.finish(job_id, f)

    @app.get("/metrics")
    def metrics():
        s = app.state.svc
        lat = sorted(s.seconds) or [0.0]
        lines = [
            f"triage_scored_total {s.scored}",
            f"triage_flagged_total {s.flagged}",
            f"triage_open_jobs {len(s.open)}",
            f'triage_latency_seconds{{quantile="0.5"}} {lat[len(lat) // 2]:.6f}',
            f'triage_latency_seconds{{quantile="0.99"}} {lat[int(len(lat) * 0.99)]:.6f}',
        ]
        return Response("\n".join(lines) + "\n", media_type="text/plain")

    return app
