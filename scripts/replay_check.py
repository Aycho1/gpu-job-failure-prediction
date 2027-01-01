"""Replay the real Venus trace: check online/offline parity, then measure HTTP latency.

python scripts/replay_check.py            parity on every Venus job
python scripts/replay_check.py --http URL  also send the first 3,000 jobs to a running service
"""

import argparse
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from triage.features import FEATURES
from triage.online import OnlineStore

ap = argparse.ArgumentParser()
ap.add_argument("--http")
args = ap.parse_args()
df = pd.read_parquet("data/helios.parquet")
df = df[df.cluster == "Venus"].reset_index(drop=True)
jobs = df[["jid", "cluster", "user_id", "vc", "gpus", "cpus", "nodes", "submit_ts", "start_ts",
           "end_ts", "state", "y"]].astype({"gpus": int, "cpus": int, "nodes": int}).to_dict("records")  # fmt: skip

store, got = OnlineStore(), np.empty((len(jobs), len(FEATURES)), dtype="float32")
for i, j in enumerate(jobs):
    x = store.features(j)
    got[i] = [x[f] for f in FEATURES]
    store.submit(j)
    store.finish(j)
want = df[FEATURES].to_numpy(dtype="float32")
result = {
    "jobs": len(jobs),
    "features": len(FEATURES),
    "mismatched_values": int((got != want).sum()),
}

if args.http:
    events = [(j["submit_ts"], 1, i, j) for i, j in enumerate(jobs[:3000])]
    events += [(j["end_ts"], 0, i, j) for i, j in enumerate(jobs[:3000])]
    events = sorted(
        (e if e[1] else (e[0], 2 if e[0] == e[3]["submit_ts"] else 0, *e[2:])) for e in events
    )
    ms = []
    with httpx.Client(base_url=args.http) as c:
        for _, kind, _, j in events:
            if kind == 1:
                body = {
                    k: j[k]
                    for k in ("cluster", "user_id", "vc", "gpus", "cpus", "nodes", "submit_ts")
                }
                t = time.perf_counter()
                r = c.post("/v1/jobs", json={"job_id": str(j["jid"]), **body})
                ms.append(1000 * (time.perf_counter() - t))
            else:
                r = c.post(
                    f"/v1/jobs/{j['jid']}/finish",
                    json={k: j[k] for k in ("start_ts", "end_ts", "state")},
                )
            r.raise_for_status()
    result["http"] = {
        "requests": len(ms),
        "p50_ms": float(np.median(ms)),
        "p99_ms": float(np.quantile(ms, 0.99)),
    }
print(json.dumps(result, indent=1))
Path("reports/replay.json").write_text(json.dumps(result, indent=2))
