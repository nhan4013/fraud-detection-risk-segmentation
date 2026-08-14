-- Phase 2: per-transaction features for Model 1 (fraud classification).
-- All customer-history features use PRECEDING-only windows (no future leakage).
DROP TABLE IF EXISTS transaction_features;

CREATE TABLE transaction_features AS
WITH bounds AS (
    -- global IQR bounds on amt, reused from EDA (Phase 1, section 7)
    SELECT
        percentile_cont(0.25) WITHIN GROUP (ORDER BY amt) AS q1,
        percentile_cont(0.75) WITHIN GROUP (ORDER BY amt) AS q3
    FROM transactions
),
category_diversity AS (
    -- customer_category_diversity is a static full-history count: Postgres window
    -- functions don't support COUNT(DISTINCT ...) OVER (...), so a running/expanding
    -- version would need a much costlier array_agg-based window. Static join instead.
    SELECT cc_num, count(DISTINCT category) AS customer_category_diversity
    FROM transactions
    GROUP BY cc_num
)
SELECT
    t.trans_num,
    t.cc_num,
    t.category,
    t.amt,
    t.is_fraud,

    extract(hour FROM t.trans_date_trans_time)::int AS hour_of_day,
    extract(isodow FROM t.trans_date_trans_time)::int AS day_of_week,
    (extract(hour FROM t.trans_date_trans_time)::int >= 22
     OR extract(hour FROM t.trans_date_trans_time)::int <= 3) AS is_night,

    count(*) OVER (
        PARTITION BY t.cc_num ORDER BY t.trans_date_trans_time
        RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW
    ) - 1 AS txn_count_last_1h,
    count(*) OVER (
        PARTITION BY t.cc_num ORDER BY t.trans_date_trans_time
        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW
    ) - 1 AS txn_count_last_24h,

    avg(t.amt) OVER (
        PARTITION BY t.cc_num ORDER BY t.trans_date_trans_time
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS customer_avg_amt_prior,
    t.amt - avg(t.amt) OVER (
        PARTITION BY t.cc_num ORDER BY t.trans_date_trans_time
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS amt_deviation_from_avg,
    t.amt / NULLIF(avg(t.amt) OVER (
        PARTITION BY t.cc_num ORDER BY t.trans_date_trans_time
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ), 0) AS amt_ratio_to_avg,

    cd.customer_category_diversity,

    (t.amt > b.q3 + 1.5 * (b.q3 - b.q1)) AS is_amt_outlier,

    -- haversine distance (km) between customer home and merchant location;
    -- LEAST/GREATEST clamp guards acos() against float rounding past [-1,1]
    6371 * acos(LEAST(1.0, GREATEST(-1.0,
        cos(radians(t.lat)) * cos(radians(t.merch_lat)) * cos(radians(t.merch_long) - radians(t.long))
        + sin(radians(t.lat)) * sin(radians(t.merch_lat))
    ))) AS distance_km

FROM transactions t
CROSS JOIN bounds b
JOIN category_diversity cd ON cd.cc_num = t.cc_num;

ALTER TABLE transaction_features ADD PRIMARY KEY (trans_num);
CREATE INDEX idx_txn_features_cc_num ON transaction_features (cc_num);
