"""Phase 5: load fraudTrain.csv + fraudTest.csv into Postgres `transactions` table."""
import os
import psycopg2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILES = ["fraudTrain.csv", "fraudTest.csv"]

STAGING_COLUMNS = [
    "idx", "trans_date_trans_time", "cc_num", "merchant", "category", "amt",
    "first", "last", "gender", "street", "city", "state", "zip", "lat", "long",
    "city_pop", "job", "dob", "trans_num", "unix_time", "merch_lat", "merch_long", "is_fraud",
]
TARGET_COLUMNS = [c for c in STAGING_COLUMNS if c != "idx"]

# staging columns are all TEXT (COPY-friendly); Postgres needs explicit casts
# when inserting text into the typed columns below.
COLUMN_CASTS = {
    "trans_date_trans_time": "timestamp",
    "cc_num": "bigint",
    "amt": "numeric",
    "zip": "integer",
    "lat": "double precision",
    "long": "double precision",
    "city_pop": "integer",
    "dob": "date",
    "unix_time": "bigint",
    "merch_lat": "double precision",
    "merch_long": "double precision",
    "is_fraud": "smallint",
}


def select_expr(col):
    return f"{col}::{COLUMN_CASTS[col]}" if col in COLUMN_CASTS else col


def load_env(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)


def main():
    load_env(os.path.join(ROOT, ".env"))
    conn = psycopg2.connect(
        host="localhost",
        port=5432,
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )
    cur = conn.cursor()

    with open(os.path.join(ROOT, "sql", "01_schema.sql")) as f:
        cur.execute(f.read())

    cur.execute(f"""
        CREATE TEMP TABLE staging (
            {", ".join(f"{c} TEXT" for c in STAGING_COLUMNS)}
        )
    """)

    for filename in DATA_FILES:
        path = os.path.join(ROOT, "data", "raw", filename)
        cur.execute("TRUNCATE staging")
        with open(path) as f:
            cur.copy_expert("COPY staging FROM STDIN WITH (FORMAT csv, HEADER true)", f)
        select_list = ", ".join(select_expr(c) for c in TARGET_COLUMNS)
        cur.execute(f"""
            INSERT INTO transactions ({", ".join(TARGET_COLUMNS)})
            SELECT {select_list} FROM staging
            ON CONFLICT (trans_num) DO NOTHING
        """)
        print(f"{filename}: loaded ({cur.rowcount} new rows)")

    conn.commit()

    cur.execute("SELECT count(*), avg(is_fraud), min(trans_date_trans_time), max(trans_date_trans_time) FROM transactions")
    total, fraud_rate, dmin, dmax = cur.fetchone()
    print(f"total={total} fraud_rate={fraud_rate:.5f} range=[{dmin}, {dmax}]")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
