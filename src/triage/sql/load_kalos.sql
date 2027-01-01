-- AcmeTrace "Kalos": an LLM-development cluster, 2023. It has no virtual clusters, so vc is constant.
CREATE OR REPLACE TABLE jobs AS
SELECT
    row_number() OVER (ORDER BY submit_time, job_id) AS jid,
    'Kalos'                                      AS cluster,
    "user"                                       AS user_id,
    'none'                                       AS vc,
    gpu_num::INTEGER                             AS gpus,
    cpu_num::INTEGER                             AS cpus,
    node_num::INTEGER                            AS nodes,
    epoch(submit_time)::BIGINT                   AS submit_ts,
    epoch(start_time)::BIGINT                    AS start_ts,
    epoch(end_time)::BIGINT                      AS end_ts,
    state,
    (state IN ('FAILED', 'TIMEOUT', 'NODE_FAIL'))::INTEGER AS y
FROM read_csv($files)
WHERE gpu_num > 0
  AND state IN ('COMPLETED', 'CANCELLED', 'FAILED', 'TIMEOUT', 'NODE_FAIL')
  AND end_time >= start_time
  AND start_time >= submit_time;
