-- Phase 2: RFM-style customer-level features for Model 2 (segmentation).
DROP TABLE IF EXISTS customer_features;

CREATE TABLE customer_features AS
WITH global_max_date AS (
    SELECT max(trans_date_trans_time) AS max_date FROM transactions
)
SELECT
    t.cc_num,
    count(*) AS frequency,
    sum(t.amt) AS monetary_total,
    avg(t.amt) AS monetary_avg,
    extract(day FROM (g.max_date - max(t.trans_date_trans_time)))::int AS recency_days,
    count(DISTINCT t.category) AS category_diversity,
    sum(t.is_fraud) AS fraud_txn_count,
    avg(t.is_fraud) AS fraud_rate,
    avg(6371 * acos(LEAST(1.0, GREATEST(-1.0,
        cos(radians(t.lat)) * cos(radians(t.merch_lat)) * cos(radians(t.merch_long) - radians(t.long))
        + sin(radians(t.lat)) * sin(radians(t.merch_lat))
    )))) AS avg_distance_km,
    min(t.trans_date_trans_time) AS first_txn_date,
    max(t.trans_date_trans_time) AS last_txn_date
FROM transactions t
CROSS JOIN global_max_date g
GROUP BY t.cc_num, g.max_date;

ALTER TABLE customer_features ADD PRIMARY KEY (cc_num);
