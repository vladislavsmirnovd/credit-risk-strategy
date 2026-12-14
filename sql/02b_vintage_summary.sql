-- Stage 2: per issue quarter, cumulative default at MOB 12 / 24 / 36, next to the quarter's grade
-- mix and the bad rate that mix would imply at development-sample (2012-14) grade bad rates.
--   mix_expected_bad_rate = sum_g share_q,g * bad_rate_dev,g
-- actual - mix_expected  = risk change not explained by the grade mix (within-grade drift).
WITH base AS (
    SELECT * FROM read_parquet('{loans}')
),
dev_grade AS (
    SELECT grade, AVG(bad) AS br_dev
    FROM base WHERE sample = 'dev'
    GROUP BY grade
),
q_grade AS (
    SELECT issue_quarter, grade,
           COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY issue_quarter) AS share
    FROM base
    GROUP BY issue_quarter, grade
),
mix AS (
    SELECT q.issue_quarter,
           SUM(q.share * d.br_dev)                                      AS mix_expected_bad_rate,
           SUM(q.share) FILTER (WHERE q.grade IN ('A', 'B'))            AS share_grade_ab,
           SUM(q.share) FILTER (WHERE q.grade IN ('E', 'F', 'G'))       AS share_grade_efg
    FROM q_grade q JOIN dev_grade d USING (grade)
    GROUP BY q.issue_quarter
),
cum AS (
    SELECT
        issue_quarter,
        COUNT(*)                                                         AS n_loans,
        AVG(CASE WHEN bad = 1 AND mob_at_default <= 12 THEN 1 ELSE 0 END) AS cum_def_mob12,
        AVG(CASE WHEN bad = 1 AND mob_at_default <= 24 THEN 1 ELSE 0 END) AS cum_def_mob24,
        AVG(CASE WHEN bad = 1 AND mob_at_default <= 36 THEN 1 ELSE 0 END) AS cum_def_mob36,
        AVG(int_rate)                                                    AS avg_int_rate
    FROM base
    GROUP BY issue_quarter
)
SELECT
    c.issue_quarter,
    c.n_loans,
    ROUND(c.cum_def_mob12, 4)                                AS cum_def_mob12,
    ROUND(c.cum_def_mob24, 4)                                AS cum_def_mob24,
    ROUND(c.cum_def_mob36, 4)                                AS cum_def_mob36,
    ROUND(c.cum_def_mob12 / c.cum_def_mob36, 3)              AS share_of_defaults_by_mob12,
    ROUND(m.share_grade_ab, 4)                               AS share_grade_ab,
    ROUND(m.share_grade_efg, 4)                              AS share_grade_efg,
    ROUND(c.avg_int_rate, 2)                                 AS avg_int_rate,
    ROUND(m.mix_expected_bad_rate, 4)                        AS mix_expected_bad_rate,
    ROUND(c.cum_def_mob36 - m.mix_expected_bad_rate, 4)      AS excess_over_mix
FROM cum c JOIN mix m USING (issue_quarter)
ORDER BY c.issue_quarter;
