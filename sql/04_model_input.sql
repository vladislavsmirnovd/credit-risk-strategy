-- Stage 4+: modelling input. One row per loan: identifiers, target, application features,
-- pricing fields (adverse selection only) and outcome fields (NPV only). Features and outcomes
-- are separated in Python by src/features.py; outcomes never enter a model.
SELECT
    id,
    sample,
    issue_year,
    issue_quarter,
    bad,
    -- application features (MODEL_FEATURES)
    loan_amnt,
    CASE
        WHEN emp_length IS NULL OR emp_length = 'n/a' THEN NULL
        WHEN emp_length = '< 1 year'  THEN 0
        WHEN emp_length = '10+ years' THEN 10
        ELSE TRY_CAST(REGEXP_EXTRACT(emp_length, '(\d+)', 1) AS INTEGER)
    END                                         AS emp_length,     -- years, numeric
    home_ownership,
    annual_inc,
    verification_status,
    purpose,
    addr_state,
    dti,
    delinq_2yrs,
    fico_range_low,
    fico_range_high,
    inq_last_6mths,
    open_acc,
    pub_rec,
    revol_bal,
    revol_util,
    total_acc,
    mort_acc,
    pub_rec_bankruptcies,
    credit_hist_months,
    -- LC pricing (adverse-selection stage only)
    int_rate,
    grade,
    sub_grade,
    -- contract and outcomes (NPV stage only)
    funded_amnt,
    installment,
    mob_at_default,
    ead,
    lgd,
    realised_profit
FROM read_parquet('{loans}')
ORDER BY id;
