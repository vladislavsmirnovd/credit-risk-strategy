-- Stage 5 diagnostic: loan size is useless alone (IV 0.0006) but may matter relative to income.
-- Bad rate by quintile of loan amount and of loan-to-income ratio, development sample only.
WITH d AS (
    SELECT bad, loan_amnt, loan_amnt / NULLIF(annual_inc, 0) AS lti
    FROM read_parquet('{loans}')
    WHERE sample = 'dev'
),
q AS (
    SELECT bad,
           NTILE(5) OVER (ORDER BY loan_amnt) AS loan_amnt_quintile,
           NTILE(5) OVER (ORDER BY lti)       AS lti_quintile,
           loan_amnt, lti
    FROM d
    WHERE lti IS NOT NULL
)
SELECT 'loan_amnt' AS measure, loan_amnt_quintile AS quintile, COUNT(*) AS n,
       MIN(loan_amnt) AS lower, MAX(loan_amnt) AS upper, AVG(bad) AS bad_rate
FROM q GROUP BY 1, 2
UNION ALL
SELECT 'loan_to_income', lti_quintile, COUNT(*), MIN(lti), MAX(lti), AVG(bad)
FROM q GROUP BY 1, 2
ORDER BY measure, quintile
