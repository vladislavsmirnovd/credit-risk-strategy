-- Stage 7: development-sample assumptions for ENPV. Mean months on book at default per dev score decile
-- (each model's own deciles) and mean observed LGD on development bads with positive exposure.
WITH dev_bads AS (
    SELECT * FROM read_parquet('{npv_input}') WHERE sample = 'dev' AND bad = 1
)
SELECT 'scorecard' AS model, decile_scorecard AS score_decile, COUNT(*) AS n_bads,
       AVG(mob_at_default) AS mean_mob_at_default, AVG(lgd) AS mean_lgd
FROM dev_bads GROUP BY 1, 2
UNION ALL
SELECT 'challenger', decile_challenger, COUNT(*), AVG(mob_at_default), AVG(lgd)
FROM dev_bads GROUP BY 1, 2
UNION ALL
SELECT 'all', NULL, COUNT(*), AVG(mob_at_default), AVG(lgd)
FROM dev_bads WHERE lgd IS NOT NULL
ORDER BY model, score_decile
