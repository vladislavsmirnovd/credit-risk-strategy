-- Stage 1 analysis: loan share and bad rate by grade, dev (2012-14) vs OOT (2015).
SELECT
    grade,
    sample,
    COUNT(*)                                                           AS n_loans,
    ROUND(COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY sample), 4)      AS share,
    AVG(bad)                                                           AS bad_rate
FROM read_parquet('{loans}')
GROUP BY grade, sample
ORDER BY grade, sample;
