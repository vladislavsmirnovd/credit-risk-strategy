-- Stage 1 checks on data/processed/loans.parquet: counts and bad rate by issue year.
SELECT
    issue_year,
    sample,
    COUNT(*)                     AS n_loans,
    SUM(bad)                     AS n_bad,
    ROUND(AVG(bad), 4)           AS bad_rate,
    ROUND(AVG(funded_amnt), 0)   AS avg_funded_amnt
FROM read_parquet('{loans}')
GROUP BY issue_year, sample
ORDER BY issue_year;
