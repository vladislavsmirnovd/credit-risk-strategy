-- Stage 1 analysis: split the dev -> OOT change in bad rate into a grade-mix effect and a
-- within-grade (rate) effect.
--   mix effect  = sum_g (w_oot_g - w_dev_g) * br_dev_g   (OOT mix priced at dev bad rates)
--   rate effect = sum_g w_oot_g * (br_oot_g - br_dev_g)   (OOT mix, change in each grade's bad rate)
-- The two add up exactly to the total change.
WITH g AS (
    SELECT
        grade,
        sample,
        COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY sample) AS w,
        AVG(bad)                                            AS br
    FROM read_parquet('{loans}')
    GROUP BY grade, sample
),
p AS (
    SELECT
        d.grade,
        d.w  AS w_dev,  d.br  AS br_dev,
        o.w  AS w_oot,  o.br  AS br_oot
    FROM g d JOIN g o ON d.grade = o.grade AND d.sample = 'dev' AND o.sample = 'oot'
)
SELECT
    ROUND(SUM(w_dev * br_dev), 4)                   AS bad_rate_dev,
    ROUND(SUM(w_oot * br_oot), 4)                   AS bad_rate_oot,
    ROUND(SUM(w_oot * br_oot) - SUM(w_dev * br_dev), 4) AS total_change,
    ROUND(SUM((w_oot - w_dev) * br_dev), 4)         AS mix_effect,
    ROUND(SUM(w_oot * (br_oot - br_dev)), 4)        AS rate_effect
FROM p;
