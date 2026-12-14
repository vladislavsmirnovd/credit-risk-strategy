-- Stage 1 data-quality checks: missing values in features and outcome anomalies.
SELECT
    COUNT(*)                                                      AS n_loans,
    COUNT(*) FILTER (WHERE id IS NULL)                            AS id_null,
    COUNT(*) FILTER (WHERE installment IS NULL)                   AS installment_null,
    COUNT(*) FILTER (WHERE funded_amnt IS NULL)                   AS funded_null,
    COUNT(*) FILTER (WHERE dti IS NULL)                           AS dti_null,
    COUNT(*) FILTER (WHERE revol_util IS NULL)                    AS revol_util_null,
    COUNT(*) FILTER (WHERE mort_acc IS NULL)                      AS mort_acc_null,
    COUNT(*) FILTER (WHERE pub_rec_bankruptcies IS NULL)          AS pub_rec_bankruptcies_null,
    COUNT(*) FILTER (WHERE credit_hist_months IS NULL)            AS credit_hist_null,
    COUNT(*) FILTER (WHERE emp_length IS NULL OR emp_length = '') AS emp_length_null,
    COUNT(*) FILTER (WHERE bad = 1 AND no_payment_flag = 1)       AS bad_no_payment,
    COUNT(*) FILTER (WHERE bad = 1 AND ead <= 0)                  AS bad_nonpositive_ead,
    COUNT(*) FILTER (WHERE bad = 1 AND lgd IS NULL)               AS bad_lgd_null,
    ROUND(AVG(lgd) FILTER (WHERE bad = 1), 4)                     AS mean_lgd_bad,
    ROUND(AVG(mob_at_default) FILTER (WHERE bad = 1), 2)          AS mean_mob_at_default,
    ROUND(AVG(realised_profit), 2)                                AS mean_realised_profit
FROM read_parquet('{loans}');
