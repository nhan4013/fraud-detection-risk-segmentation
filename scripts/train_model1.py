"""Phase 3: Model 1 - fraud classifiers compared on a time-based holdout.

Models: Logistic Regression (baseline) -> Decision Tree -> Random Forest / XGBoost
(progression called out in plan.md, and "decision trees" is an explicit JD talking point).
Imbalance handling: class_weight / scale_pos_weight (chosen over SMOTE - simpler, no
synthetic rows to generate/validate, and works well for tree ensembles at this scale).
"""
import os
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sqlalchemy import create_engine
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, classification_report
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# day_of_week kept as raw 1-7 ordinal (not cyclic-encoded) - tree splits handle it fine,
# ponytail: sin/cos encoding if weekday-boundary (Sun/Mon) effects turn out to matter.
NUMERIC = ["amt", "hour_of_day", "day_of_week", "txn_count_last_1h", "txn_count_last_24h",
           "customer_avg_amt_prior", "amt_deviation_from_avg", "amt_ratio_to_avg",
           "customer_category_diversity", "distance_km", "is_night", "is_amt_outlier"]
CATEGORICAL = ["category"]
TARGET = "is_fraud"
SPLIT_DATE = "2020-08-01"  # ~80/20 time-based split over the 2019-01..2020-12 range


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
    df = pd.read_sql("""
        SELECT f.*, t.trans_date_trans_time
        FROM transaction_features f
        JOIN transactions t ON t.trans_num = f.trans_num
    """, engine)
    df["is_night"] = df["is_night"].astype(int)
    df["is_amt_outlier"] = df["is_amt_outlier"].astype(int)
    # only a customer's very first transaction has no prior history (999 rows) - neutral fill
    df["customer_avg_amt_prior"] = df["customer_avg_amt_prior"].fillna(df["amt"])
    df["amt_deviation_from_avg"] = df["amt_deviation_from_avg"].fillna(0)
    df["amt_ratio_to_avg"] = df["amt_ratio_to_avg"].fillna(1.0)
    return df


def build_pipeline(classifier):
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", preprocessor), ("clf", classifier)])


def evaluate(name, pipe, X_test, y_test, results):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc_pr = average_precision_score(y_test, proba)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    results[name] = {
        "auc_pr": auc_pr,
        "precision_fraud_at_0.5": report["1"]["precision"],
        "recall_fraud_at_0.5": report["1"]["recall"],
        "f1_fraud_at_0.5": report["1"]["f1-score"],
    }
    print(f"{name}: AUC-PR={auc_pr:.4f} precision={report['1']['precision']:.3f} "
          f"recall={report['1']['recall']:.3f} f1={report['1']['f1-score']:.3f}")
    return proba


def recall_floor_operating_point(y_test, proba, recall_floor=0.90):
    """Highest-precision threshold that still keeps recall >= recall_floor
    (plan.md: prioritize recall since false negatives are costly)."""
    prec, rec, thresh = precision_recall_curve(y_test, proba)
    idx = np.where(rec[:-1] >= recall_floor)[0]
    if len(idx) == 0:
        return None
    i = idx[-1]
    return {"threshold": float(thresh[i]), "precision": float(prec[i]), "recall": float(rec[i])}


def main():
    df = load_data()
    train = df[df.trans_date_trans_time < SPLIT_DATE]
    test = df[df.trans_date_trans_time >= SPLIT_DATE]
    print(f"train={len(train)} ({train.is_fraud.mean()*100:.3f}% fraud), "
          f"test={len(test)} ({test.is_fraud.mean()*100:.3f}% fraud)")

    X_train, y_train = train[NUMERIC + CATEGORICAL], train[TARGET]
    X_test, y_test = test[NUMERIC + CATEGORICAL], test[TARGET]
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "decision_tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced",
                                                 n_jobs=-1, random_state=0),
        "xgboost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                  scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
                                  n_jobs=-1, random_state=0),
    }

    results, fitted, probas = {}, {}, {}
    for name, clf in models.items():
        pipe = build_pipeline(clf)
        pipe.fit(X_train, y_train)
        probas[name] = evaluate(name, pipe, X_test, y_test, results)
        fitted[name] = pipe

    plt.figure(figsize=(7, 6))
    for name, proba in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, proba)
        plt.plot(rec, prec, label=f"{name} (AUC-PR={results[name]['auc_pr']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curve (time-based test set)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "pr_curve.png"), dpi=120)
    plt.close()

    best_name = max(results, key=lambda k: results[k]["auc_pr"])
    best_pipe = fitted[best_name]
    op_point = recall_floor_operating_point(y_test, probas[best_name])
    print(f"\nBest model: {best_name}")
    print(f"Operating point (recall >= 90%): {op_point}")

    joblib.dump(best_pipe, os.path.join(MODELS_DIR, "model1_best.pkl"))
    with open(os.path.join(MODELS_DIR, "model1_metrics.json"), "w") as f:
        json.dump({
            "results": results,
            "best_model": best_name,
            "split_date": SPLIT_DATE,
            "n_train": len(train),
            "n_test": len(test),
            "recall_floor_90pct_operating_point": op_point,
        }, f, indent=2)

    # SHAP - TreeExplainer only makes sense for the tree-based models we trained
    if best_name in ("random_forest", "xgboost", "decision_tree"):
        prep = best_pipe.named_steps["prep"]
        clf = best_pipe.named_steps["clf"]
        sample = X_test.sample(n=min(5000, len(X_test)), random_state=0)
        X_sample_transformed = prep.transform(sample)
        feature_names = prep.get_feature_names_out()
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_sample_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        plt.figure()
        shap.summary_plot(shap_values, X_sample_transformed, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(MODELS_DIR, "shap_summary.png"), dpi=120, bbox_inches="tight")
        plt.close()
        print("SHAP summary saved to models/shap_summary.png")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
