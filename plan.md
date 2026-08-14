# Project Plan: Fraud Detection & Customer Risk Segmentation

> Side project to showcase skills for the **Data Scientist – CMC Global** JD (risk analytics, credit scoring, fraud detection, campaign analytics)

---

## 1. Background & Goal

The JD asks for the ability to run **end-to-end analytics engagements**: problem framing, EDA, feature engineering, modeling (regression/classification/clustering/decision trees), presenting insights via dashboards for non-technical stakeholders, and tracking realized business value. This project is designed to hit all of those in a single pipeline, while leaning on real banking/payments background (CASA, cards, payment gateway) as a differentiator versus a typical pure-DS candidate.

**Goal:** Build a transaction analytics system that solves two problems in parallel on the same dataset:
1. Fraud detection (classification)
2. Customer risk segmentation (clustering) → campaign recommendations

---

## 2. Business Problem Framing

- **Problem statement:** Banks/card issuers lose money because fraud isn't caught in time, and campaigns are inefficient because all customers are treated as one group.
- **Hypotheses to test:**
  - H1: Fraudulent transactions show distinct patterns in timing, category, and amount compared to normal transactions.
  - H2: Customers can be grouped into segments with distinct spending behavior and risk profiles, enabling personalized campaigns.
- **Expected actionable outcome:** A real-time risk scoring model + a segment report with concrete recommended actions (block/review transactions, target campaigns by segment).

---

## 3. Dataset

- **Source:** [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (Kaggle, generated with Sparkov)
- **Scale:** ~1.85M rows, 23 columns, 1,000 customers, 800 merchants, covering 01/2019–12/2020
- **Why this one:** Includes `merchant`, `category`, `amt`, `trans_date_trans_time`, and customer-level fields (city, state, job, dob, lat/long) — unlike the popular ULB Credit Card Fraud dataset, it is **not PCA-anonymized**, so real feature engineering is possible, and there's enough customer-level data to build segmentation, not just classification.
- **Note:** Fraud rate is very low (~0.5%) → needs imbalanced-data handling (class weighting, SMOTE, or evaluating with AUC-PR instead of accuracy).

---

## 4. Pipeline Overview

```mermaid
flowchart LR
    A[Raw transactions CSV] --> B[SQL layer - PostgreSQL]
    B --> C[EDA]
    C --> D[Feature Engineering]
    D --> E[Model 1: Fraud Classification]
    D --> F[Model 2: Customer Segmentation]
    E --> G[Streamlit Dashboard]
    F --> G
    G --> H[Business recommendation / exec summary]
```

---

## 5. Phase-by-Phase Detail

### Phase 1 — EDA
- Fraud rate by category, merchant, time of day, day of week
- Distribution of `amt` for fraud vs. normal transactions
- Check imbalance, missing values, outliers

### Phase 2 — Feature Engineering
- RFM-style aggregates per customer (Recency, Frequency, Monetary)
- Transaction velocity: number of transactions in the last 1h/24h
- Deviation from the customer's average ticket size
- Diversity of merchant categories used
- Customer–merchant distance (using lat/long)
- Time-based features: hour, day of week, "unusual timing" flag

### Phase 3 — Model 1: Fraud Detection (Classification)
- Baseline: Logistic Regression
- Upgrade: Decision Tree → Random Forest / XGBoost
- Handle imbalance: class_weight or SMOTE
- Evaluation: AUC-PR, Precision/Recall (prioritize Recall since false negatives are costly)
- Model explainability: SHAP values for top fraud drivers

### Phase 4 — Model 2: Customer Risk Segmentation (Clustering)
- Standardize customer-level features, choose K via Elbow/Silhouette
- K-means → name segments in business terms, e.g.:
  - "High spender – low risk" → upsell premium card
  - "New card – high risk" → increase authentication/monitoring
  - "Low activity" → win-back campaign
- Map each segment to one concrete action (risk action or marketing action)

### Phase 5 — SQL Layer
- Load data into PostgreSQL (matches the stack used at your current job)
- Write SQL for aggregation/feature extraction instead of doing everything in pandas
- (Optional) Write an equivalent feature-engineering job in PySpark to show awareness of large-scale data processing (Hive/Spark, per the JD)

### Phase 6 — Dashboard & Storytelling
- Streamlit app including:
  - Fraud trend over time/category
  - Risk score distribution
  - Per-segment overview + recommended action
  - Estimated business value: "blocking X% of fraud ≈ saving $Y"

### Phase 7 (bonus, optional) — Executive Summary
- A one-page summary as if presenting to a non-technical stakeholder: problem → key findings → recommended actions

---

## 6. Tech Stack

| Area | Tools |
|---|---|
| Data processing | pandas, SQL (PostgreSQL) |
| ML | scikit-learn (Logistic Regression, Random Forest, K-means), XGBoost |
| Model explainability | SHAP |
| Dashboard | Streamlit / Plotly |
| (Optional) Big data | PySpark |
| (Optional) Serving | FastAPI endpoint for real-time risk scoring |

---

## 7. Success Metrics

- Fraud model: AUC-PR, Recall at an acceptable Precision threshold
- Segmentation: Silhouette score + business-interpretability of each segment
- Dashboard: conveys the insight to a non-technical viewer in under 2 minutes

---

## 8. Suggested Timeline (part-time)

| Week | Work |
|---|---|
| Week 1 | EDA + Feature engineering + SQL layer |
| Week 2 | Model 1 (fraud) + Model 2 (segmentation) + basic Dashboard |
| (Buffer) | Polish dashboard, write README, executive summary, prep talking points |

---

## 9. Portfolio/CV Deliverables

- GitHub repo: EDA/feature-engineering notebook, model training scripts, SQL scripts, Streamlit app
- Clear README: problem → approach → results → business impact (with numbers)
- Live dashboard demo (Streamlit Cloud deploy, or a short recorded video if not deployed)
- CV bullet example: *"Built end-to-end fraud detection & customer risk segmentation pipeline on 1.8M+ simulated transactions; achieved AUC-PR X, identified N customer segments driving Y% actionable campaign recommendations."*

---

## 10. Interview Talking Points (JD → project mapping)

| JD requirement | Where it shows up in the project |
|---|---|
| End-to-end analytics engagement | Full pipeline, Phases 1–6 |
| Data mining, statistical analysis, modeling | EDA + Feature engineering + Model 1/2 |
| Regression, classification, clustering, decision trees | Logistic Regression, Random Forest/Decision Tree, K-means |
| Strong SQL, large-scale data processing (Hive/Spark) | Phase 5 (SQL + optional PySpark) |
| Visualization dashboards, reports | Streamlit dashboard |
| Tracking realized business value | Estimated $ saved from blocked fraud |
| Risk analytics, credit scoring, fraud detection | Model 1 |
| Marketing/campaign analytics | Model 2 + per-segment recommended action |
| Explaining to non-technical audiences | Executive summary (Phase 7) |
| Payments/banking domain knowledge | Real experience at Galaxy FinX (CASA, cards, payment gateway) |