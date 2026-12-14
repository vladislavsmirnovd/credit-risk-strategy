-- Stage 3: September balance (BILL_AMT1, NT$) by September bucket.
-- Negative bills are credit balances owed TO the cardholder: no credit exposure, floored at 0.
SELECT
    s.bucket,
    COUNT(*)                                        AS n_cards,
    COUNT(*) FILTER (WHERE c.BILL_AMT1 < 0)         AS n_negative_bill,
    SUM(GREATEST(c.BILL_AMT1, 0))                   AS exposure,
    SUM(c.BILL_AMT1)                                AS raw_bill_sum
FROM card_status s
JOIN cards c USING (card_id)
WHERE s.month_idx = 6
GROUP BY s.bucket
ORDER BY s.bucket;
