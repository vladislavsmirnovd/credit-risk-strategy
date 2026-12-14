-- Stage 1: analysis sample for Dataset A (Lending Club).
-- 36-month loans issued {start} .. {end}; bad/good flag; derived fields; outcome fields.
-- Read every column as text and cast explicitly: the raw CSV has footer rows and mixed types.

CREATE OR REPLACE TEMP VIEW lc_raw AS
SELECT *
FROM read_csv('{raw}', all_varchar = true, header = true, compression = 'gzip');

-- Population before the status filter (term + issue window), kept to log dropped statuses.
CREATE OR REPLACE TEMP TABLE lc_window AS
SELECT
    *,
    TRY_STRPTIME(issue_d, '%b-%Y')::DATE AS issue_dt
FROM lc_raw
WHERE TRY_CAST(TRIM(REPLACE(term, 'months', '')) AS INTEGER) = {term}
  AND TRY_STRPTIME(issue_d, '%b-%Y')::DATE BETWEEN DATE '{start}' AND DATE '{end}';

CREATE OR REPLACE TEMP TABLE status_log AS
SELECT
    loan_status,
    COUNT(*) AS n_rows,
    CASE
        WHEN loan_status IN ({bad_list}) THEN 'bad'
        WHEN loan_status IN ({good_list}) THEN 'good'
        ELSE 'dropped'
    END AS outcome_class
FROM lc_window
GROUP BY loan_status;

CREATE OR REPLACE TEMP TABLE loans AS
WITH typed AS (
    SELECT
        TRY_CAST(id AS BIGINT)                            AS id,
        issue_dt                                          AS issue_d,
        loan_status,
        CASE WHEN loan_status IN ({bad_list}) THEN 1 ELSE 0 END AS bad,
        -- application features
        TRY_CAST(loan_amnt AS DOUBLE)                     AS loan_amnt,
        TRY_CAST(REPLACE(int_rate, '%', '') AS DOUBLE)    AS int_rate,
        grade,
        sub_grade,
        emp_length,
        home_ownership,
        TRY_CAST(annual_inc AS DOUBLE)                    AS annual_inc,
        verification_status,
        purpose,
        addr_state,
        TRY_CAST(dti AS DOUBLE)                           AS dti,
        TRY_CAST(delinq_2yrs AS DOUBLE)                   AS delinq_2yrs,
        TRY_CAST(fico_range_low AS DOUBLE)                AS fico_range_low,
        TRY_CAST(fico_range_high AS DOUBLE)               AS fico_range_high,
        TRY_CAST(inq_last_6mths AS DOUBLE)                AS inq_last_6mths,
        TRY_CAST(open_acc AS DOUBLE)                      AS open_acc,
        TRY_CAST(pub_rec AS DOUBLE)                       AS pub_rec,
        TRY_CAST(revol_bal AS DOUBLE)                     AS revol_bal,
        TRY_CAST(REPLACE(revol_util, '%', '') AS DOUBLE)  AS revol_util,
        TRY_CAST(total_acc AS DOUBLE)                     AS total_acc,
        TRY_CAST(mort_acc AS DOUBLE)                      AS mort_acc,
        TRY_CAST(pub_rec_bankruptcies AS DOUBLE)          AS pub_rec_bankruptcies,
        TRY_STRPTIME(earliest_cr_line, '%b-%Y')::DATE     AS earliest_cr_line,
        -- contract terms
        TRY_CAST(funded_amnt AS DOUBLE)                   AS funded_amnt,
        TRY_CAST(installment AS DOUBLE)                   AS installment,
        -- post-issue fields: OUTCOMES ONLY, never features
        TRY_CAST(total_pymnt AS DOUBLE)                   AS total_pymnt,
        TRY_CAST(total_rec_prncp AS DOUBLE)               AS total_rec_prncp,
        TRY_CAST(recoveries AS DOUBLE)                    AS recoveries,
        TRY_CAST(collection_recovery_fee AS DOUBLE)       AS collection_recovery_fee,
        TRY_STRPTIME(last_pymnt_d, '%b-%Y')::DATE         AS last_pymnt_d
    FROM lc_window
    WHERE loan_status IN ({bad_list}) OR loan_status IN ({good_list})
)
SELECT
    *,
    -- derived fields
    STRFTIME(issue_d, '%Y-%m')                                        AS issue_month,
    YEAR(issue_d) || 'Q' || QUARTER(issue_d)                          AS issue_quarter,
    YEAR(issue_d)                                                     AS issue_year,
    DATE_DIFF('month', earliest_cr_line, issue_d)                     AS credit_hist_months,
    (fico_range_low + fico_range_high) / 2.0                          AS fico_mid,
    CASE WHEN YEAR(issue_d) IN ({dev_years}) THEN 'dev'
         WHEN YEAR(issue_d) IN ({oot_years}) THEN 'oot' END           AS sample,
    -- outcome fields (bad loans only)
    CASE WHEN bad = 1 THEN
        -- No charge-off date in LC data: proxy = months to last payment + 1.
        -- No payment at all -> default in month 1. Capped at the 36-month term.
        LEAST({term}, GREATEST(1, COALESCE(DATE_DIFF('month', issue_d, last_pymnt_d), 0) + 1))
    END                                                               AS mob_at_default,
    CASE WHEN bad = 1 AND last_pymnt_d IS NULL THEN 1 ELSE 0 END      AS no_payment_flag,
    CASE WHEN bad = 1 THEN funded_amnt - total_rec_prncp END          AS ead,
    CASE WHEN bad = 1 AND funded_amnt - total_rec_prncp > 0 THEN
        LEAST(1.0, GREATEST(0.0,
            1 - (recoveries - collection_recovery_fee) / (funded_amnt - total_rec_prncp)))
    END                                                               AS lgd,
    total_pymnt - funded_amnt                                         AS realised_profit
FROM typed;

COPY loans TO '{out}' (FORMAT PARQUET);
