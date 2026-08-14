"""Phase 6: Streamlit dashboard - fraud trend, risk scoring, segments, business value."""
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NUMERIC = ["amt", "hour_of_day", "day_of_week", "txn_count_last_1h", "txn_count_last_24h",
           "customer_avg_amt_prior", "amt_deviation_from_avg", "amt_ratio_to_avg",
           "customer_category_diversity", "distance_km", "is_night", "is_amt_outlier"]
CATEGORICAL = ["category"]
TEST_SPLIT_DATE = "2020-08-01"


def load_env(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)


@st.cache_resource
def get_engine():
    load_env(os.path.join(ROOT, ".env"))
    return create_engine(
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@localhost:5432/{os.environ['POSTGRES_DB']}"
    )


@st.cache_resource
def get_model():
    return joblib.load(os.path.join(ROOT, "models", "model1_best.pkl"))


@st.cache_data
def load_monthly_trend():
    return pd.read_sql("""
        SELECT date_trunc('month', trans_date_trans_time)::date AS month,
               count(*) AS n_trans, sum(is_fraud) AS n_fraud,
               round(100.0*avg(is_fraud), 4) AS fraud_rate_pct
        FROM transactions GROUP BY month ORDER BY month
    """, get_engine())


@st.cache_data
def load_category_fraud():
    return pd.read_sql("""
        SELECT category, count(*) AS n_trans, round(100.0*avg(is_fraud), 3) AS fraud_rate_pct
        FROM transactions GROUP BY category ORDER BY fraud_rate_pct DESC
    """, get_engine())


@st.cache_data
def load_segment_summary():
    return pd.read_sql("""
        SELECT segment_name, recommended_action, count(*) AS n_customers,
               round(avg(monetary_total)::numeric, 2) AS avg_monetary_total,
               round((100.0*avg(fraud_rate))::numeric, 2) AS avg_fraud_rate_pct
        FROM customer_segments
        GROUP BY segment_name, recommended_action
        ORDER BY n_customers DESC
    """, get_engine())


@st.cache_data
def score_test_set():
    df = pd.read_sql(f"""
        SELECT f.*, t.trans_date_trans_time
        FROM transaction_features f
        JOIN transactions t ON t.trans_num = f.trans_num
        WHERE t.trans_date_trans_time >= '{TEST_SPLIT_DATE}'
    """, get_engine())
    df["is_night"] = df["is_night"].astype(int)
    df["is_amt_outlier"] = df["is_amt_outlier"].astype(int)
    df["customer_avg_amt_prior"] = df["customer_avg_amt_prior"].fillna(df["amt"])
    df["amt_deviation_from_avg"] = df["amt_deviation_from_avg"].fillna(0)
    df["amt_ratio_to_avg"] = df["amt_ratio_to_avg"].fillna(1.0)
    model = get_model()
    df["risk_score"] = model.predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]
    return df


st.set_page_config(page_title="Fraud Detection & Risk Segmentation", layout="wide")
st.title("Fraud Detection & Customer Risk Segmentation")
st.caption("1.85M simulated card transactions (2019-01 to 2020-12) - SQL feature engineering, "
           "XGBoost fraud classifier, K-means customer segmentation.")

# --- Fraud trend ---
st.header("1. Fraud trend")
col1, col2 = st.columns(2)
with col1:
    trend = load_monthly_trend()
    fig = px.line(trend, x="month", y="fraud_rate_pct", markers=True,
                  title="Monthly fraud rate (%)", labels={"fraud_rate_pct": "Fraud rate (%)"})
    st.plotly_chart(fig, use_container_width=True)
with col2:
    cat = load_category_fraud()
    fig = px.bar(cat, x="fraud_rate_pct", y="category", orientation="h",
                 title="Fraud rate by merchant category (%)",
                 labels={"fraud_rate_pct": "Fraud rate (%)"})
    fig.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(fig, use_container_width=True)

# --- Model 1: risk scoring ---
st.header("2. Fraud model - risk score distribution")
test_df = score_test_set()
fig = px.histogram(
    test_df, x="risk_score", color=test_df["is_fraud"].map({0: "Normal", 1: "Fraud"}),
    nbins=60, barmode="overlay", log_y=True, opacity=0.7,
    title="Predicted risk score distribution (test period, Aug-Dec 2020)",
    labels={"color": "Actual label"},
)
st.plotly_chart(fig, use_container_width=True)

sh_col, pr_col = st.columns(2)
with sh_col:
    st.image(os.path.join(ROOT, "models", "shap_summary.png"), caption="Top fraud drivers (SHAP, XGBoost)")
with pr_col:
    st.image(os.path.join(ROOT, "models", "pr_curve.png"), caption="Precision-Recall by model")

# --- Business value ---
st.header("3. Business value at a chosen risk threshold")
threshold = st.slider("Flag transactions with risk score >=", 0.0, 1.0, 0.80, 0.01)
pred = test_df["risk_score"] >= threshold
is_fraud = test_df["is_fraud"] == 1

n_flagged = int(pred.sum())
tp = int((pred & is_fraud).sum())
fp = int((pred & ~is_fraud).sum())
total_fraud = int(is_fraud.sum())
total_fraud_dollars = test_df.loc[is_fraud, "amt"].sum()
fraud_dollars_caught = test_df.loc[pred & is_fraud, "amt"].sum()
legit_dollars_flagged = test_df.loc[pred & ~is_fraud, "amt"].sum()
precision = tp / n_flagged if n_flagged else 0.0
recall = tp / total_fraud if total_fraud else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Fraud transactions caught", f"{tp:,} / {total_fraud:,}", f"{recall*100:.1f}% recall")
m2.metric("Fraud $ caught", f"${fraud_dollars_caught:,.0f}",
          f"{fraud_dollars_caught/total_fraud_dollars*100:.1f}% of ${total_fraud_dollars:,.0f} total")
m3.metric("Precision at this threshold", f"{precision*100:.1f}%")
m4.metric("Legit transactions flagged (friction cost)", f"{fp:,}", f"${legit_dollars_flagged:,.0f}")
st.caption("Trade-off, not a free lunch: a lower threshold catches more fraud $ but flags more "
           "legitimate transactions for review. Move the slider to see the trade-off directly.")

# --- Customer segments ---
st.header("4. Customer risk segments")
segments = load_segment_summary()
fig = px.bar(segments, x="segment_name", y="n_customers", color="segment_name",
             title="Customers per segment")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(segments, use_container_width=True, hide_index=True)
