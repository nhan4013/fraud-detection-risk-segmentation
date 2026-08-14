"""Phase 2: build transaction_features and customer_features tables."""
import os
import time
import psycopg2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SQL_FILES = ["02_features_transaction.sql", "03_features_customer.sql"]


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

    for filename in SQL_FILES:
        t0 = time.time()
        with open(os.path.join(ROOT, "sql", filename)) as f:
            cur.execute(f.read())
        conn.commit()
        print(f"{filename}: done in {time.time() - t0:.1f}s")

    cur.execute("SELECT count(*) FROM transaction_features")
    print("transaction_features rows:", cur.fetchone()[0])
    cur.execute("SELECT count(*) FROM customer_features")
    print("customer_features rows:", cur.fetchone()[0])

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
