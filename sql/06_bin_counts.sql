-- Stage 6: loan counts per bin, for every binned column (model score deciles and feature bins),
-- by sample, issue year and issue quarter. PSI is computed from these counts in Python.
WITH long AS (
    UNPIVOT (
        SELECT sample, issue_year, issue_quarter, {cols}
        FROM read_parquet('{src}')
    )
    ON {cols}
    INTO NAME variable VALUE bin
)
SELECT variable, sample, issue_year, issue_quarter, bin, COUNT(*) AS n
FROM long
GROUP BY ALL
ORDER BY variable, issue_quarter, bin
