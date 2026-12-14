-- Stage 6: actual bad rate vs mean predicted PD of each model, by issue quarter.
SELECT issue_quarter,
       ANY_VALUE(sample)      AS sample,
       COUNT(*)               AS n_loans,
       AVG(bad)               AS bad_rate,
       AVG(pd_scorecard)      AS mean_pd_scorecard,
       AVG(pd_challenger)     AS mean_pd_challenger,
       AVG(score_scorecard)   AS mean_score_scorecard,
       AVG(score_challenger)  AS mean_score_challenger
FROM read_parquet('{src}')
GROUP BY issue_quarter
ORDER BY issue_quarter
