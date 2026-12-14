-- Stage 8: within each score decile, split loans into int_rate terciles (1 = cheapest third) and compare bad rates.
-- Terciles are formed inside each decile, so the comparison is between loans with (almost) the same score.
WITH t AS (
    SELECT sample, {decile} AS decile, bad, int_rate, {score} AS score,
           NTILE({n_groups}) OVER (PARTITION BY sample, {decile} ORDER BY int_rate, id) AS rate_tercile
    FROM read_parquet('{input}')
)
SELECT '{model}' AS model, sample, decile, rate_tercile,
       COUNT(*)                         AS n,
       AVG(bad::INT)                    AS bad_rate,
       AVG(int_rate)                    AS mean_int_rate,
       MIN(int_rate)                    AS min_int_rate,
       MAX(int_rate)                    AS max_int_rate,
       AVG(score)                       AS mean_score
FROM t
GROUP BY ALL
ORDER BY sample, decile, rate_tercile
