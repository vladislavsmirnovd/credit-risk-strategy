-- Stage 7: one row per loan with contract terms, outcomes and both models' PD / score / dev score decile.
SELECT l.id, l.sample, l.issue_year, l.bad,
       l.funded_amnt, l.installment, l.int_rate, l.mob_at_default, l.lgd, l.realised_profit,
       -- realised cash flows (approximate timing: payments spread evenly up to the last payment month)
       l.total_pymnt, l.recoveries, l.collection_recovery_fee,
       GREATEST(1, COALESCE(DATE_DIFF('month', l.issue_d, l.last_pymnt_d), 0) + 1) AS months_paid,
       s.pd              AS pd_scorecard,
       s.score           AS score_scorecard,
       s.score_decile    AS decile_scorecard,
       c.pd_challenger,
       c.score_challenger,
       c.score_decile_challenger AS decile_challenger
FROM read_parquet('{loans}') l
JOIN read_parquet('{scored}') s USING (id)
JOIN read_parquet('{challenger}') c USING (id)
ORDER BY l.id
