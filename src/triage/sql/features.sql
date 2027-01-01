-- Point-in-time features. Everything here is knowable at the moment a job is submitted.
--
-- The trap: a user's *previous* job is often still running when they submit the next one, so its
-- outcome is not known yet. History is therefore keyed on END time, never on submission order,
-- and joined with a strict "ended before this submission" ASOF join.
--
-- Windowed counts come from two ASOF joins on a running total: total(now) - total(now - window).

-- ---------- running totals of FINISHED jobs ----------
CREATE OR REPLACE TEMP TABLE fin_user AS
WITH seq AS (
    SELECT cluster, user_id, end_ts, jid, y, (state = 'CANCELLED')::INTEGER AS c,
           end_ts - start_ts AS dur,
           count(*) OVER w AS n, sum(y) OVER w AS f, sum((state = 'CANCELLED')::INTEGER) OVER w AS k,
           sum(y) OVER (PARTITION BY cluster, user_id ORDER BY end_ts, jid
                        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS last5_f
    FROM jobs
    WINDOW w AS (PARTITION BY cluster, user_id ORDER BY end_ts, jid ROWS UNBOUNDED PRECEDING)
)
SELECT * FROM seq
-- several jobs can end in the same second: keep the last so each key/time pair is unique
QUALIFY row_number() OVER (PARTITION BY cluster, user_id, end_ts ORDER BY jid DESC) = 1;

CREATE OR REPLACE TEMP TABLE fin_shape AS
WITH seq AS (
    SELECT cluster, user_id, gpus, cpus, nodes, end_ts, jid, y,
           count(*) OVER w AS n, sum(y) OVER w AS f
    FROM jobs
    WINDOW w AS (PARTITION BY cluster, user_id, gpus, cpus, nodes
                 ORDER BY end_ts, jid ROWS UNBOUNDED PRECEDING)
)
SELECT * FROM seq
QUALIFY row_number() OVER (PARTITION BY cluster, user_id, gpus, cpus, nodes, end_ts
                           ORDER BY jid DESC) = 1;

CREATE OR REPLACE TEMP TABLE fin_vc AS
SELECT cluster, vc, end_ts,
       sum(count(*)) OVER w AS n, sum(sum(y)) OVER w AS f
FROM jobs GROUP BY cluster, vc, end_ts
WINDOW w AS (PARTITION BY cluster, vc ORDER BY end_ts);

CREATE OR REPLACE TEMP TABLE fin_cluster AS
SELECT cluster, end_ts,
       sum(count(*)) OVER w AS n, sum(sum(y)) OVER w AS f
FROM jobs GROUP BY cluster, end_ts
WINDOW w AS (PARTITION BY cluster ORDER BY end_ts);

-- ---------- running totals of SUBMITTED jobs ----------
CREATE OR REPLACE TEMP TABLE sub_user AS
SELECT cluster, user_id, submit_ts,
       sum(count(*)) OVER (PARTITION BY cluster, user_id ORDER BY submit_ts) AS n
FROM jobs GROUP BY cluster, user_id, submit_ts;

-- ---------- assemble ----------
CREATE OR REPLACE TABLE features AS
SELECT
    j.jid, j.cluster, j.user_id, j.vc, j.submit_ts, j.start_ts, j.end_ts, j.state, j.y,
    j.gpus, j.cpus, j.nodes,
    coalesce(u.n, 0)                        AS u_n,
    coalesce(u.f, 0)                        AS u_f,
    coalesce(u.k, 0)                        AS u_k,
    coalesce(u.last5_f, 0)                  AS u_last5_f,
    coalesce(u.y, -1)                       AS u_last_y,
    coalesce(u.c, -1)                       AS u_last_c,
    coalesce(u.dur, -1)                     AS u_last_dur,
    coalesce(j.submit_ts - u.end_ts, -1)    AS u_since_end,
    coalesce(u.n, 0) - coalesce(u1.n, 0)    AS u_n_1h,
    coalesce(u.f, 0) - coalesce(u1.f, 0)    AS u_f_1h,
    coalesce(u.n, 0) - coalesce(ud.n, 0)    AS u_n_24h,
    coalesce(u.f, 0) - coalesce(ud.f, 0)    AS u_f_24h,
    coalesce(s.n, 0)                        AS s_n,
    coalesce(s.n, 0) - coalesce(s10.n, 0)   AS s_n_10m,
    coalesce(j.submit_ts - s.submit_ts, -1) AS s_since,
    coalesce(p.n, 0)                        AS p_n,
    coalesce(p.f, 0)                        AS p_f,
    coalesce(p.y, -1)                       AS p_last_y,
    coalesce(v.n, 0) - coalesce(vd.n, 0)    AS v_n_24h,
    coalesce(v.f, 0) - coalesce(vd.f, 0)    AS v_f_24h,
    coalesce(c.n, 0) - coalesce(c1.n, 0)    AS c_n_1h,
    coalesce(c.f, 0) - coalesce(c1.f, 0)    AS c_f_1h
FROM jobs j
ASOF LEFT JOIN fin_user u     ON j.cluster = u.cluster   AND j.user_id = u.user_id   AND j.submit_ts > u.end_ts
ASOF LEFT JOIN fin_user u1    ON j.cluster = u1.cluster  AND j.user_id = u1.user_id  AND j.submit_ts - 3600 > u1.end_ts
ASOF LEFT JOIN fin_user ud    ON j.cluster = ud.cluster  AND j.user_id = ud.user_id  AND j.submit_ts - 86400 > ud.end_ts
ASOF LEFT JOIN sub_user s     ON j.cluster = s.cluster   AND j.user_id = s.user_id   AND j.submit_ts > s.submit_ts
ASOF LEFT JOIN sub_user s10   ON j.cluster = s10.cluster AND j.user_id = s10.user_id AND j.submit_ts - 600 > s10.submit_ts
ASOF LEFT JOIN fin_shape p    ON j.cluster = p.cluster   AND j.user_id = p.user_id   AND j.gpus = p.gpus
                             AND j.cpus = p.cpus         AND j.nodes = p.nodes       AND j.submit_ts > p.end_ts
ASOF LEFT JOIN fin_vc v       ON j.cluster = v.cluster   AND j.vc = v.vc             AND j.submit_ts > v.end_ts
ASOF LEFT JOIN fin_vc vd      ON j.cluster = vd.cluster  AND j.vc = vd.vc            AND j.submit_ts - 86400 > vd.end_ts
ASOF LEFT JOIN fin_cluster c  ON j.cluster = c.cluster   AND j.submit_ts > c.end_ts
ASOF LEFT JOIN fin_cluster c1 ON j.cluster = c1.cluster  AND j.submit_ts - 3600 > c1.end_ts
ORDER BY j.jid;
