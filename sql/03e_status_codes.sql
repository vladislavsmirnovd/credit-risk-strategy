-- Stage 3 data check: raw PAY code frequencies by month (exposes coding differences between months).
SELECT
    pay,
    COUNT(*) FILTER (WHERE month = 'Apr') AS apr,
    COUNT(*) FILTER (WHERE month = 'May') AS may,
    COUNT(*) FILTER (WHERE month = 'Jun') AS jun,
    COUNT(*) FILTER (WHERE month = 'Jul') AS jul,
    COUNT(*) FILTER (WHERE month = 'Aug') AS aug,
    COUNT(*) FILTER (WHERE month = 'Sep') AS sep
FROM card_status
GROUP BY pay
ORDER BY pay;
