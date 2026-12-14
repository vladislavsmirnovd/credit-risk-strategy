-- Stage 8: one row per loan with Lending Club's price (int_rate, sub_grade) and both models' score / dev decile.
-- Price is used here only: it never enters either model (independent score by design).
SELECT l.id, l.sample, l.issue_year, l.issue_quarter, l.bad,
       l.int_rate, l.grade, l.sub_grade, l.funded_amnt, l.installment, l.annual_inc,
       s.score           AS score_scorecard,
       s.score_decile    AS decile_scorecard,
       c.score_challenger,
       c.score_decile_challenger AS decile_challenger
FROM read_parquet('{loans}') l
JOIN read_parquet('{scored}') s USING (id)
JOIN read_parquet('{challenger}') c USING (id)
ORDER BY l.id
