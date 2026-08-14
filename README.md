# Fraud Detection & Customer Risk Segmentation

End-to-end analytics pipeline on 1.85M+ simulated card transactions: real-time fraud
scoring (classification) and customer risk segmentation (clustering) on the same dataset,
from raw CSV to SQL to ML to a live dashboard.

Full non-technical write-up: [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md)

## Problem

Card issuers lose money two ways: fraud that isn't caught fast enough, and marketing/risk
programs that treat every customer the same. This project builds (1) a model that scores
each transaction's fraud risk and (2) customer segments so risk and marketing teams can act
differently per segment instead of one blanket policy.

- **Dataset**: [Kaggle - Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
  (Sparkov-simulated), 1,852,394 transactions, 999 customers, Jan 2019 - Dec 2020, 0.521% fraud rate.

## Approach / Pipeline

```mermaid
flowchart LR
    A[Raw CSV] --> B[PostgreSQL]
    B --> C[EDA - SQL]
    C --> D[Feature Engineering - SQL window functions]
    D --> E[Model 1: Fraud Classification]
    D --> F[Model 2: Customer Segmentation]
    E --> G[Streamlit Dashboard]
    F --> G
```

| Phase | What | Where |
|---|---|---|
| 5. SQL layer | Load into Postgres | [sql/01_schema.sql](sql/01_schema.sql), [scripts/load_data.py](scripts/load_data.py) |
| 1. EDA | Fraud rate by time/category/amount, missing values, outliers | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) |
| 2. Feature engineering | RFM, velocity (1h/24h), spend deviation, distance, category diversity - all in SQL | [sql/02_features_transaction.sql](sql/02_features_transaction.sql), [sql/03_features_customer.sql](sql/03_features_customer.sql), [notebooks/02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb) |
| 3. Model 1 - Fraud classification | Logistic Regression -> Decision Tree -> Random Forest / XGBoost, class-weighted, SHAP | [scripts/train_model1.py](scripts/train_model1.py) |
| 4. Model 2 - Segmentation | K-means on RFM + risk features, k chosen via silhouette | [scripts/train_model2.py](scripts/train_model2.py) |
| 6. Dashboard | Streamlit: fraud trend, risk scoring, segments, business value | [dashboard/app.py](dashboard/app.py) |
| 7. Executive summary | One-pager for a non-technical stakeholder | [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) |

## Results

**Model 1 - fraud classification** (evaluated on a time-based holdout, Aug-Dec 2020, never seen in training):

| Model | AUC-PR | Precision @ 0.5 | Recall @ 0.5 |
|---|---|---|---|
| Logistic Regression (baseline) | 0.232 | 3.1% | 89.5% |
| Decision Tree | 0.332 | 8.5% | 95.2% |
| Random Forest | 0.792 | 18.2% | 95.2% |
| **XGBoost (best)** | **0.848** | 25.9% | 94.3% |

Tuned to a 90% recall floor, XGBoost operates at **42.3% precision** and catches **96.8% of
fraud dollar value** in the test period. Top SHAP drivers: transaction amount, night-time flag,
hour of day, and the ratio of the amount to that customer's own average spend.

**Model 2 - customer segmentation** (K-means, k=4, silhouette 0.586, chosen within a
business-nameable k=3-6 range):

| Segment | N | Fraud rate | Action |
|---|---|---|---|
| Top Spenders | 153 | ~0% | Upsell premium card |
| High-Value Regulars | 337 | ~0% | Cross-sell / retention offers |
| Core / Everyday Customers | 418 | ~1% | Standard campaigns |
| High-Risk / Compromised Accounts | 91 | **100%** | Immediate review + step-up auth, excluded from marketing |

Full findings: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), [notebooks/02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb).

## Business Impact

Over the 5-month test period, total fraud exposure was **$901,380**. Operating the fraud
model at the tuned threshold would have caught **$872,903 (96.8%)** of that, while flagging
**$1.10M** in legitimate transactions for extra review - a real operational cost, weighed
openly against the fraud caught. Annualized: **~$2.1M in fraud exposure caught per year** on
this transaction volume. Details: [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md).

## Tech Stack

| Area | Tools |
|---|---|
| Data processing | pandas, SQL (PostgreSQL) |
| ML | scikit-learn (Logistic Regression, Decision Tree, Random Forest, K-means), XGBoost |
| Model explainability | SHAP |
| Dashboard | Streamlit, Plotly |
| Infra | Docker (Postgres) |

## Repo Structure

```
sql/            schema + feature-engineering SQL
scripts/        load_data.py, build_features.py, train_model1.py, train_model2.py
notebooks/      EDA and feature-engineering notebooks
dashboard/      Streamlit app
models/         trained model, metrics, charts (SHAP, PR curve, elbow/silhouette)
```

## Setup / Run it yourself

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in a Postgres password
docker compose up -d   # starts Postgres

# get the dataset (needs a Kaggle API token, see kaggle.com/settings/api)
venv/bin/kaggle datasets download -d kartik2112/fraud-detection -p data/raw --unzip

venv/bin/python scripts/load_data.py        # Phase 5
venv/bin/python scripts/build_features.py   # Phase 2
venv/bin/python scripts/train_model1.py     # Phase 3
venv/bin/python scripts/train_model2.py     # Phase 4
venv/bin/streamlit run dashboard/app.py     # Phase 6
```
