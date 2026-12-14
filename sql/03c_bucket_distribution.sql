-- Stage 3: number and share of cards in each bucket, per month.
SELECT
    month_idx,
    month,
    bucket,
    COUNT(*)                                                        AS n_cards,
    COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY month_idx)          AS share
FROM card_status
GROUP BY month_idx, month, bucket
ORDER BY month_idx, bucket;
