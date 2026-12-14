-- Stage 3: transition counts between consecutive months.
-- A transition is (bucket in month t) -> (bucket in month t+1) for the same card.
-- Only pairs whose starting month lies in [{from_start}, {from_end}] are counted
-- (1..5 = all five pairs Apr->Sep; 1..3 = Apr->May, May->Jun, Jun->Jul for the backtest).
SELECT
    a.bucket   AS from_bucket,
    b.bucket   AS to_bucket,
    COUNT(*)   AS n
FROM card_status a
JOIN card_status b
  ON a.card_id = b.card_id AND b.month_idx = a.month_idx + 1
WHERE a.month_idx BETWEEN {from_start} AND {from_end}
GROUP BY a.bucket, b.bucket
ORDER BY a.bucket, b.bucket;
