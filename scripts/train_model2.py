"""Phase 4: Model 2 - customer risk segmentation via K-means.

SEGMENT_NAMES / SEGMENT_ACTIONS are filled in AFTER inspecting the real cluster
profiles from a first run (models/segment_profiles.csv) - business names should
describe actual cluster centers, not a guess made before seeing the data.
"""
import os
import json

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURES = ["recency_days", "frequency", "monetary_total", "category_diversity", "fraud_rate"]
K_RANGE = range(2, 9)
K_BUSINESS_RANGE = (3, 6)  # keeps final segment count small enough to name/action

# filled in from the verified k=4 cluster profile (models/segment_profiles.csv):
#   0: freq~1081, monetary~$76.9k, fraud_rate~1%   -> core/everyday, near-zero risk
#   1: freq~10,   monetary~$6.0k,  fraud_rate=100% -> every transaction is fraud (91 customers, verified)
#   2: freq~2462, monetary~$161.9k,fraud_rate~0%   -> high-value regulars, zero risk
#   3: freq~3726, monetary~$278.1k,fraud_rate~0%   -> top spenders, zero risk
SEGMENT_NAMES = {
    0: "Core / Everyday Customers",
    1: "High-Risk / Compromised Accounts",
    2: "High-Value Regulars",
    3: "Top Spenders",
}
SEGMENT_ACTIONS = {
    0: "Standard engagement campaigns; baseline monitoring",
    1: "Immediate fraud review + step-up authentication; exclude from marketing sends",
    2: "Cross-sell / loyalty retention offers",
    3: "Upsell premium card, priority perks",
}


def load_env(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)


def load_data():
    load_env(os.path.join(ROOT, ".env"))
    engine = create_engine(
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@localhost:5432/{os.environ['POSTGRES_DB']}"
    )
    return pd.read_sql("SELECT * FROM customer_features", engine), engine


def main():
    df, engine = load_data()
    X = df[FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    inertias, sils = {}, {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_scaled)
        inertias[k] = km.inertia_
        sils[k] = silhouette_score(X_scaled, km.labels_)
        print(f"k={k}: inertia={km.inertia_:.1f} silhouette={sils[k]:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(list(inertias.keys()), list(inertias.values()), marker="o")
    ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia"); ax[0].set_title("Elbow")
    ax[1].plot(list(sils.keys()), list(sils.values()), marker="o")
    ax[1].set_xlabel("k"); ax[1].set_ylabel("Silhouette score"); ax[1].set_title("Silhouette")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "segment_k_selection.png"), dpi=120)
    plt.close()

    best_k = max(range(K_BUSINESS_RANGE[0], K_BUSINESS_RANGE[1] + 1), key=lambda k: sils[k])
    print(f"\nChosen k={best_k} (best silhouette within business-nameable range {K_BUSINESS_RANGE})")

    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=0).fit(X_scaled)
    df["cluster"] = kmeans.labels_

    profile = df.groupby("cluster")[FEATURES + ["monetary_avg"]].mean()
    profile["n_customers"] = df.groupby("cluster").size()
    profile = profile.round(2)
    print("\nCluster profile (raw feature means):")
    print(profile.to_string())
    profile.to_csv(os.path.join(MODELS_DIR, "segment_profiles.csv"))

    df["segment_name"] = df["cluster"].map(SEGMENT_NAMES).fillna("cluster_" + df["cluster"].astype(str))
    df["recommended_action"] = df["cluster"].map(SEGMENT_ACTIONS).fillna("(pending review)")

    out = df[["cc_num", "cluster", "segment_name", "recommended_action"] + FEATURES]
    out.to_sql("customer_segments", engine, if_exists="replace", index=False)

    joblib.dump({"scaler": scaler, "kmeans": kmeans, "features": FEATURES},
                os.path.join(MODELS_DIR, "model2_kmeans.pkl"))
    with open(os.path.join(MODELS_DIR, "model2_metrics.json"), "w") as f:
        json.dump({
            "k": best_k, "silhouette": sils[best_k],
            "silhouette_by_k": sils, "inertia_by_k": inertias,
        }, f, indent=2)

    print(f"\ncustomer_segments written to Postgres ({len(out)} rows)")


if __name__ == "__main__":
    main()
