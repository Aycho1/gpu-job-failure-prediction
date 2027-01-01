-- One row per GPU job with a final state. Timestamps become epoch seconds so window
-- arithmetic is exact and identical in SQL and in the Python online store.
CREATE OR REPLACE TABLE jobs AS
SELECT
    row_number() OVER (ORDER BY submit_time, cluster, job_id, start_time) AS jid,
    cluster,
    "user"                                       AS user_id,
    vc,
    gpu_num::INTEGER                             AS gpus,
    cpu_num::INTEGER                             AS cpus,
    node_num::INTEGER                            AS nodes,
    epoch(submit_time)::BIGINT                   AS submit_ts,
    epoch(start_time)::BIGINT                    AS start_ts,
    epoch(end_time)::BIGINT                      AS end_ts,
    state,
    (state IN ('FAILED', 'TIMEOUT', 'NODE_FAIL'))::INTEGER AS y
FROM (
    SELECT *, split_part(filename, '/', -2) AS cluster
    FROM read_csv($files, filename = true, nullstr = ['NULL', 'None', ''])
)
WHERE gpu_num > 0
  AND state IN ('COMPLETED', 'CANCELLED', 'FAILED', 'TIMEOUT', 'NODE_FAIL')
  AND end_time >= start_time
  AND start_time >= submit_time;
