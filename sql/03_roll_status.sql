-- Stage 3: UCI credit-card panel in long form, one row per card x month, with delinquency bucket.
-- Month order April -> September: PAY_6 = Apr (1) ... PAY_0 = Sep (6).
-- Bucket: PAY <= 0 -> Current (-2 no use, -1 paid in full, 0 revolving), 1 -> 30, 2 -> 60, >= 3 -> 90+.
CREATE OR REPLACE TEMP TABLE cards AS
SELECT ROW_NUMBER() OVER () AS card_id, *
FROM read_parquet('{uci}');

CREATE OR REPLACE TEMP TABLE card_status AS
WITH long AS (
    SELECT card_id, 1 AS month_idx, 'Apr' AS month, PAY_6 AS pay FROM cards UNION ALL
    SELECT card_id, 2, 'May', PAY_5 FROM cards UNION ALL
    SELECT card_id, 3, 'Jun', PAY_4 FROM cards UNION ALL
    SELECT card_id, 4, 'Jul', PAY_3 FROM cards UNION ALL
    SELECT card_id, 5, 'Aug', PAY_2 FROM cards UNION ALL
    SELECT card_id, 6, 'Sep', PAY_0 FROM cards
)
SELECT
    card_id, month_idx, month, pay,
    CASE WHEN pay <= 0 THEN 'Current'
         WHEN pay = 1  THEN '30'
         WHEN pay = 2  THEN '60'
         ELSE '90+' END AS bucket
FROM long;

SELECT COUNT(*) AS n_rows, COUNT(DISTINCT card_id) AS n_cards FROM card_status;
