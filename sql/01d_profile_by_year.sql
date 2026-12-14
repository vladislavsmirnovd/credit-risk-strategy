-- Stage 1 analysis: borrower, pricing and outcome profile by issue year.
SELECT
    issue_year,
    COUNT(*)                                                   AS n_loans,
    ROUND(AVG(bad), 4)                                         AS bad_rate,
    ROUND(AVG(fico_mid), 1)                                    AS avg_fico,
    ROUND(AVG(int_rate), 2)                                    AS avg_int_rate,
    ROUND(AVG(dti), 2)                                         AS avg_dti,
    ROUND(MEDIAN(annual_inc), 0)                               AS median_income,
    ROUND(AVG(loan_amnt), 0)                                   AS avg_loan_amnt,
    ROUND(AVG(revol_util), 1)                                  AS avg_revol_util,
    ROUND(AVG(inq_last_6mths), 2)                              AS avg_inq_6m,
    ROUND(AVG(CASE WHEN grade IN ('A', 'B') THEN 1 ELSE 0 END), 4)      AS share_grade_ab,
    ROUND(AVG(CASE WHEN grade IN ('E', 'F', 'G') THEN 1 ELSE 0 END), 4) AS share_grade_efg,
    ROUND(AVG(CASE WHEN verification_status = 'Not Verified' THEN 1 ELSE 0 END), 4) AS share_not_verified,
    ROUND(AVG(CASE WHEN purpose = 'debt_consolidation' THEN 1 ELSE 0 END), 4)       AS share_debt_consol,
    ROUND(AVG(lgd) FILTER (WHERE bad = 1), 4)                  AS mean_lgd,
    ROUND(AVG(mob_at_default) FILTER (WHERE bad = 1), 1)       AS mean_mob_default,
    ROUND(AVG(realised_profit), 0)                             AS avg_profit_per_loan,
    ROUND(SUM(realised_profit) / SUM(funded_amnt), 4)          AS profit_over_funded,
    ROUND(AVG(realised_profit) FILTER (WHERE bad = 0), 0)      AS avg_profit_good,
    ROUND(AVG(realised_profit) FILTER (WHERE bad = 1), 0)      AS avg_profit_bad
FROM read_parquet('{loans}')
GROUP BY issue_year
ORDER BY issue_year;
