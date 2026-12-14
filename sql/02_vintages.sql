-- Stage 2: vintage curves. For each issue quarter and each month on book (MOB) 1..36,
-- the cumulative share of the quarter's loans that had defaulted by that month.
-- Default month = mob_at_default (proxy: last payment + 1, see NOTES).
-- Denominator = all loans issued in the quarter (goods and bads), fixed over MOB.
WITH vint AS (
    SELECT issue_quarter, COUNT(*) AS n_loans
    FROM read_parquet('{loans}')
    GROUP BY issue_quarter
),
defaults AS (
    SELECT issue_quarter, mob_at_default AS mob, COUNT(*) AS n_def
    FROM read_parquet('{loans}')
    WHERE bad = 1
    GROUP BY issue_quarter, mob_at_default
),
grid AS (
    SELECT v.issue_quarter, v.n_loans, m.range AS mob
    FROM vint v CROSS JOIN range(1, {term} + 1) m
)
SELECT
    g.issue_quarter,
    g.mob,
    g.n_loans,
    COALESCE(d.n_def, 0)                                                      AS n_def_in_month,
    SUM(COALESCE(d.n_def, 0)) OVER (PARTITION BY g.issue_quarter ORDER BY g.mob) AS cum_def,
    SUM(COALESCE(d.n_def, 0)) OVER (PARTITION BY g.issue_quarter ORDER BY g.mob)
        / g.n_loans                                                           AS cum_default_rate
FROM grid g
LEFT JOIN defaults d USING (issue_quarter, mob)
ORDER BY g.issue_quarter, g.mob;
