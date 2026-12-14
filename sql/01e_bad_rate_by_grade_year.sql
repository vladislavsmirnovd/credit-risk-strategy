-- Stage 1 analysis: loan share and bad rate by grade and issue year.
SELECT
    grade,
    issue_year,
    COUNT(*)                                                                AS n_loans,
    ROUND(COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY issue_year), 4)       AS share_of_year,
    ROUND(AVG(bad), 4)                                                      AS bad_rate,
    ROUND(AVG(int_rate), 2)                                                 AS avg_int_rate
FROM read_parquet('{loans}')
GROUP BY grade, issue_year
ORDER BY grade, issue_year;
