-- Stage 1 analysis: bad rate by FICO band, dev vs OOT (does the same FICO carry more risk in 2015?).
SELECT
    CASE
        WHEN fico_mid < 680 THEN '1: <680'
        WHEN fico_mid < 700 THEN '2: 680-699'
        WHEN fico_mid < 720 THEN '3: 700-719'
        WHEN fico_mid < 750 THEN '4: 720-749'
        ELSE '5: 750+'
    END                                                    AS fico_band,
    COUNT(*) FILTER (WHERE sample = 'dev')                 AS n_dev,
    COUNT(*) FILTER (WHERE sample = 'oot')                 AS n_oot,
    ROUND(AVG(bad) FILTER (WHERE sample = 'dev'), 4)       AS bad_rate_dev,
    ROUND(AVG(bad) FILTER (WHERE sample = 'oot'), 4)       AS bad_rate_oot
FROM read_parquet('{loans}')
GROUP BY fico_band
ORDER BY fico_band;
