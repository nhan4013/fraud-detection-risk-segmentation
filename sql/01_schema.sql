-- Phase 5: raw transactions table (loaded from Kaggle fraudTrain.csv + fraudTest.csv)
CREATE TABLE IF NOT EXISTS transactions (
    trans_num TEXT PRIMARY KEY,
    trans_date_trans_time TIMESTAMP,
    cc_num BIGINT,
    merchant TEXT,
    category TEXT,
    amt NUMERIC(10, 2),
    first TEXT,
    last TEXT,
    gender TEXT,
    street TEXT,
    city TEXT,
    state TEXT,
    zip INTEGER,
    lat DOUBLE PRECISION,
    long DOUBLE PRECISION,
    city_pop INTEGER,
    job TEXT,
    dob DATE,
    unix_time BIGINT,
    merch_lat DOUBLE PRECISION,
    merch_long DOUBLE PRECISION,
    is_fraud SMALLINT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transactions_cc_num ON transactions (cc_num);
CREATE INDEX IF NOT EXISTS idx_transactions_trans_time ON transactions (trans_date_trans_time);
CREATE INDEX IF NOT EXISTS idx_transactions_is_fraud ON transactions (is_fraud);
