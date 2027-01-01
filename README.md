# GPU Job Failure Prediction

[![ci](https://github.com/Aycho1/gpu-job-failure-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Aycho1/gpu-job-failure-prediction/actions/workflows/ci.yml)

Predicts, at the moment a job is submitted to a shared GPU cluster, whether it will fail.

On a busy cluster, a job can wait hours in the queue and then crash in its first minutes. If a likely crash is spotted at submission, the job can get a short pre-flight run first, and its owner sees the error message hours earlier.

The project covers the whole path: 1.58 million real jobs, point-in-time features in SQL, time-based validation, a scoring API that computes the same features live, and monitoring.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="PR-AUC on the September 2020 holdout: LightGBM 0.803, logistic regression 0.786, user's last five jobs 0.678, user's last job 0.501, constant 0.153" src="docs/results-light.svg">
</picture>

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [API](#api) · [Reproduce the results](#reproduce-the-results) · [Project layout](#project-layout) · [Limitations](#limitations) · [Design notes](docs/DESIGN.md)

## Data

| Trace | Jobs | Period | Used for |
|---|---|---|---|
| [Helios](https://github.com/S-Lab-System-Group/HeliosData), four SenseTime clusters | 1,580,410 | April to September 2020 | Training, model choice, holdout |
| [AcmeTrace](https://github.com/InternLM/AcmeTrace), one LLM cluster | 19,904 | 2023 | Checking transfer to a newer cluster |

The traces are not stored here. `triage.data` downloads them from their authors' repositories.

## Results

September 2020 was held out. Configurations were chosen on June to August. One row is one *burst*: jobs a user submits in the same second with the same shape count once, because a check would run once.

| Model | PR-AUC | ROC-AUC | Precision, top 10% | Recall, top 10% |
|---|---|---|---|---|
| Constant (15.3% fail) | 0.153 | 0.500 | 15.4% | 10.0% |
| User's last job failed | 0.501 | 0.811 | 66.0% | 43.1% |
| User's last five jobs | 0.678 | 0.891 | 78.8% | 51.4% |
| Logistic regression | 0.786 | 0.942 | 81.0% | 52.8% |
| **LightGBM** | **0.803** | **0.947** | **82.6%** | **53.9%** |

LightGBM beats logistic regression by 0.017 PR-AUC (95% interval 0.008 to 0.043, resampling users). That is a real but small gain: most of the improvement over the simple rules comes from the features.

### What else the experiments showed

- **Careless history inflates the score.** Treating a previous job's outcome as known while it is still running reports 0.814 PR-AUC on August. The honest pipeline gets 0.788, and the careless model given live data gets 0.782.
- **Monthly retraining bought little.** A model trained before June still scores 0.795 on September, against 0.803 for one trained before September. The features carry recent history, so the model does not have to.
- **Transfer is partial.** Unchanged on the 2023 LLM cluster, the model ranks well (ROC-AUC 0.901) but its calibration error rises from 0.004 to 0.081. That test covers only 7 users.
- **The usual drift alarm is useless here.** A population stability index (PSI) above 0.25 fires on 27 of 27 September days. Limits based on August's normal variation fire on 9, and the performance alarm on none.

### Would it save waiting time?

Not clearly more than a simple rule. In a replay of the logs, a job was considered for a pre-flight run once it had queued for 10 minutes. With the threshold fixed on August data, September would have had 17.4% of queued bursts pre-flighted, covering 45% (95% interval 36% to 55%) of the 2,979 queue hours that came before a crash within five minutes. About 1 in 4 flagged bursts was such a crash, against 1 in 11 overall.

At a 20% budget the model caught more hours than every baseline in June, July and August, but in September "user's last five jobs" caught 52% and the model 50%.

Ranking by failure risk alone would be the wrong policy: the top 10% by failure probability covered only 7% of the avoidable waiting, because most failures hardly queue. That September figure prompted the queue-based policy above, so September was not completely unseen for the policy. Its model and threshold use only earlier data.

## How it works

```mermaid
flowchart LR
  subgraph Offline
    T[Job traces] --> D[(DuckDB<br/>jobs table)]
    D --> Q[features.sql<br/>ASOF joins]
    Q --> TR[Time-based backtest<br/>and training]
    TR --> M[LightGBM models]
    TR --> R[reports/, MLflow]
  end
  subgraph Online
    S[Scheduler hook] --> A[FastAPI]
    A --> L[(SQLite event log)]
    L --> O[OnlineStore<br/>live counts]
    O --> P[Prediction]
  end
  M --> P
  Q <-. "parity test: 38 features,<br/>zero mismatches" .-> O
```

- **Point-in-time features** ([`features.sql`](src/triage/sql/features.sql)). A user's previous job is often still running when they submit the next one, so its outcome is not known yet. History is keyed on when a job *ended* and joined with a strict "before this submission".
- **Online and offline parity** ([`online.py`](src/triage/online.py)). The service updates the same counts one event at a time. Replaying all 125,303 jobs of the Venus cluster gave zero mismatches across 38 features.
- **Time-based validation** ([`train.py`](src/triage/train.py)). Each month is predicted by a model trained only on jobs that had finished before it began.
- **Monitoring** ([`monitor.py`](src/triage/monitor.py)). Input drift is checked the same day; performance and calibration once outcomes arrive.

[docs/DESIGN.md](docs/DESIGN.md) explains the main decisions and what each one costs.

## Quick start

The trained models are included, so the service runs without downloading any data.

```bash
git clone https://github.com/Aycho1/gpu-job-failure-prediction
cd gpu-job-failure-prediction
docker build -t gpu-job-triage .
docker run -p 8000:8000 -v triage:/state gpu-job-triage
```

Without Docker, using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run uvicorn triage.api:create_app --factory
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/jobs` | Record a submission and return its failure risk |
| `POST /v1/jobs/{id}/finish` | Report how a job ended, which updates the history |
| `GET /metrics` | Counts and latency in Prometheus text format |
| `GET /health` | Health check |
| `GET /docs` | Interactive documentation |

Submit a job for a user with no history:

```bash
curl -X POST localhost:8000/v1/jobs -H 'content-type: application/json' -d '{
  "job_id": "1", "cluster": "A", "user_id": "u", "vc": "v",
  "gpus": 8, "cpus": 32, "nodes": 1, "submit_ts": 1600000000}'
```

```json
{"job_id": "1", "p_failure": 0.115, "p_quick_failure": 0.027, "preflight_if_queued_10_min": false}
```

Report that it crashed after a minute, then submit the same kind of job again:

```bash
curl -X POST localhost:8000/v1/jobs/1/finish -H 'content-type: application/json' \
  -d '{"start_ts": 1600000060, "end_ts": 1600000120, "state": "FAILED"}'

curl -X POST localhost:8000/v1/jobs -H 'content-type: application/json' -d '{
  "job_id": "2", "cluster": "A", "user_id": "u", "vc": "v",
  "gpus": 8, "cpus": 32, "nodes": 1, "submit_ts": 1600000300}'
```

```json
{"job_id": "2", "p_failure": 0.648, "p_quick_failure": 0.633, "preflight_if_queued_10_min": true}
```

Probabilities are rounded here. Measured locally over HTTP on 3,000 real jobs, a submission took 2.0 ms at the median and 4.2 ms at the 99th percentile.

## Reproduce the results

The full run takes about ten minutes on 4 cores.

```bash
uv sync
uv run python -m triage.data                            # download, check and build features
uv run python -m triage.train                           # backtest and holdout, logged to MLflow
uv run python -m triage.experiments policy              # pre-flight policy, June to August
uv run python -m triage.experiments policy --holdout    # September, saves the served model
uv run python -m triage.experiments leakage
uv run python -m triage.experiments transfer
uv run python -m triage.monitor
uv run python scripts/plot_results.py                   # redraws the chart above
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Every number in this README comes from a file in [`reports/`](reports).

### Tests

```bash
uv run pytest
```

Twelve tests cover the "nothing from the future" rule, online and offline parity, the metrics, and the API, including bad input and a restart. CI also runs the linter and builds the Docker image.

## Project layout

| Path | Contents |
|---|---|
| `src/triage/data.py` | Downloads and validates the traces |
| `src/triage/sql/` | Loads the traces and builds point-in-time features |
| `src/triage/features.py` | The feature maths shared by training and serving |
| `src/triage/models.py` | Baselines, logistic regression and LightGBM |
| `src/triage/train.py` | Monthly backtest, model choice and the September holdout |
| `src/triage/evaluate.py` | Metrics, bursts and user-level bootstrap intervals |
| `src/triage/experiments.py` | Policy, leakage and transfer experiments |
| `src/triage/online.py`, `api.py` | Live feature counts and the FastAPI service |
| `src/triage/monitor.py` | Drift and performance checks |
| `scripts/` | Full parity replay, latency benchmark and the chart |
| `models/`, `reports/` | Trained models and measured results |

## Limitations

- The policy result is a replay of logs. It assumes a crash within five minutes would also show up in a pre-flight run; no pre-flight was ever run.
- `CANCELLED` counts as "did not fail", although some users cancel jobs that are already broken.
- The traces have no job names, scripts or error logs, which would probably help most.
- One user submitted about 40% of September's jobs. Bursts and user-level intervals reduce that influence but do not remove it.
- The service holds state in one process and has no authentication. It has not been deployed. Running several copies would need a shared store such as Redis.
- State grows with history and is never trimmed.

## Credits

The data comes from two papers, and both traces are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- Hu et al., *Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters*, SC '21 ([Helios](https://github.com/S-Lab-System-Group/HeliosData))
- Hu et al., *Characterization of Large Language Model Development in the Datacenter*, NSDI '24 ([AcmeTrace](https://github.com/InternLM/AcmeTrace))

The models and reports in this repository were derived from those traces by cleaning them, building features and training on them. The authors were not involved in this project.
