-- Stage 3: share of cards that were in 90+ in at least one month of [{m_start}, {m_end}].
-- With 90+ absorbing, d·P^k forecasts "has reached 90+", not "is in 90+ now";
-- this is the like-for-like actual for that forecast.
SELECT
    COUNT(DISTINCT card_id) FILTER (WHERE bucket = '90+')
        / (SELECT COUNT(DISTINCT card_id) FROM card_status) AS share_ever_90
FROM card_status
WHERE month_idx BETWEEN {m_start} AND {m_end};
