-- Stage 3 data check: key roll rates for each consecutive month pair separately
-- (shows whether one pair behaves differently from the others).
SELECT
    a.month || '->' || b.month                                                        AS pair,
    COUNT(*) FILTER (WHERE a.bucket = 'Current')                                      AS n_from_current,
    AVG(CASE WHEN b.bucket = '30'  THEN 1.0 ELSE 0 END) FILTER (WHERE a.bucket = 'Current') AS current_to_30,
    AVG(CASE WHEN b.bucket = '60'  THEN 1.0 ELSE 0 END) FILTER (WHERE a.bucket = 'Current') AS current_to_60,
    COUNT(*) FILTER (WHERE a.bucket = '60')                                           AS n_from_60,
    AVG(CASE WHEN b.bucket = 'Current' THEN 1.0 ELSE 0 END) FILTER (WHERE a.bucket = '60')  AS d60_to_current,
    AVG(CASE WHEN b.bucket = '90+' THEN 1.0 ELSE 0 END) FILTER (WHERE a.bucket = '60')      AS d60_to_90,
    COUNT(*) FILTER (WHERE a.bucket = '90+')                                          AS n_from_90,
    AVG(CASE WHEN b.bucket = '90+' THEN 1.0 ELSE 0 END) FILTER (WHERE a.bucket = '90+')     AS d90_stay
FROM card_status a
JOIN card_status b ON a.card_id = b.card_id AND b.month_idx = a.month_idx + 1
GROUP BY a.month_idx, a.month, b.month
ORDER BY a.month_idx;
