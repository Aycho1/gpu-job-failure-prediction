# Design notes

Why the project is built the way it is, and what each choice costs. Results are in the [README](../README.md#results).

## The decision this supports

A scheduler has to choose, for each waiting job, whether a short pre-flight run is worth it. That shapes three things:

- The prediction must use only what is known when the job is submitted.
- What matters is the top of the ranking, because only some jobs can be checked.
- A probability is more useful than a yes or no, because the budget can change.

## Label availability is the main trap

Users often submit a new job while the previous one is still running. Joining on "the user's previous submission" would hand the model an outcome that nobody knew yet.

`features.sql` avoids this by keying history on **end time** and joining with a strict "ended before this submission". The training cutoff follows the same rule: a training set for June holds jobs that had *finished* before June, not jobs submitted before June.

The size of the mistake was measured. The careless version reports 0.814 PR-AUC on August instead of 0.788, and given the history a live system really has, it drops to 0.782. It looks better and works worse.

A test flips every outcome that was unknown at a cutoff and checks that no earlier feature moves.

## One definition of each feature, computed two ways

Training needs features for 1.58 million past jobs at once. Serving needs them for one job now. Two implementations usually drift apart, so:

- SQL and the live `OnlineStore` produce only raw counts.
- Both pass those counts through the same `derive` function, which holds all the maths.
- A test replays a small trace through both and requires exact equality. `scripts/replay_check.py` does the same for all 125,303 jobs of the Venus cluster.

Windowed counts ("failures in the last 24 hours") are differences between two running totals. In SQL that is two ASOF joins; in Python it is two lookups in a sorted list.

## Choices and their costs

| Decision | Why | Cost |
|---|---|---|
| Split by month, never at random | Jobs a user submits minutes apart are near copies, and a random split puts copies on both sides | Fewer test periods |
| Count a burst once | One user can submit hundreds of identical jobs in a second, and one check would cover them all | Scores are not comparable with per-job results |
| PR-AUC and recall at a fixed budget | Only 15% of bursts fail, so ROC-AUC looks high even when many flags are wrong | PR-AUC changes with the failure rate |
| Resample users for intervals | One user's jobs succeed or fail together, so there are far fewer independent observations than rows | Wider, more honest intervals |
| Shrink failure rates toward 15% | "1 failure in 1 job" should not read as 100% | A prior that was chosen by hand |
| No cluster or user id as a feature | The model has to work for new users and new clusters | It cannot learn that one cluster is special |
| LightGBM rather than logistic regression | Higher PR-AUC in all four test months, at 2 ms per request | A small gain (0.017) for a model that is harder to explain |
| State in memory, rebuilt from an event log | Fast, simple, and a restart recovers exactly the same state | One process only |

## Monitoring

Input drift can be checked the same day. Performance cannot, because a job's outcome is known only when it ends. `monitor.py` therefore grades each day on the jobs that had finished within 24 hours after it closed.

The common rule of thumb, alert when PSI passes 0.25, fired every day in September while the model kept working. One day of a cluster never looks like a five-month average. The limits here come from August's own day-to-day variation instead, and a drift alarm is a prompt to look rather than proof of harm.

## What would change at a larger scale

- Move the counts to a shared store and partition events by user, so several copies of the service can run.
- Keep the event log as the source of truth, and trim history that no window needs.
- Add authentication and a queue for finish events that arrive late.
- Run real pre-flight checks on a small share of jobs, because the replay cannot show whether they would reveal the crash.
