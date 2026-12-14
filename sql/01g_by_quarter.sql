-- Stage 1 analysis: volume, bad rate and pricing by issue quarter.
SELECT
    issue_quarter,
    COUNT(*)                     AS n_loans,
    ROUND(AVG(bad), 4)           AS bad_rate,
    ROUND(AVG(int_rate), 2)      AS avg_int_rate,
    ROUND(AVG(fico_mid), 1)      AS avg_fico
FROM read_parquet('{loans}')
GROUP BY issue_quarter
ORDER BY issue_quarter;
