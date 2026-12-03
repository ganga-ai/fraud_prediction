# Banking Fraud Detection

**Live demo:** https://fraudpredictionscore.streamlit.app/

Predicts fraudulent bank transactions from a synthetic Canadian banking dataset (150,000 transactions, about 1% fraud). The project covers the full pipeline: SQL extraction, time-based split, feature engineering, modeling, and evaluation.

## Approach

- **Data:** SQLite database with 11 tables (customers, accounts, cards, vendors, transactions, fraud labels). It is synthetic and not included in this repo.
- **Target:** a transaction is fraud if it appears in `fraud_transaction`.
- **Split:** time-based, 70% train / 15% validation / 15% test (no random shuffling).
- **Features:** transaction attributes, customer and account attributes, behavioral features (amount vs. customer average, transaction velocity, new country/vendor, time since last transaction), and home-to-vendor distance.
- **Leakage controls:** behavioral features use past transactions only. `risk_score`, `flag_date`, `account_status` and `card_status` are excluded because they are set after fraud is detected.
- **Models:** logistic regression (baseline) and gradient boosting (final).
- **Metric:** PR-AUC. Accuracy is misleading at a 1% fraud rate.

## Results

| Model | Validation PR-AUC |
|---|---|
| Logistic regression | 0.46 |
| Gradient boosting | 0.87 |

**Final test results** (gradient boosting, threshold 0.821 chosen on validation for 70% precision):

- PR-AUC: **0.72** (random baseline: about 0.008)
- Recall: **71%** (133 of 187 frauds caught)
- Precision: **62%** (133 of 214 alerts are real fraud)

Top drivers (permutation importance): transaction amount, transaction type, vendor category, hour of day, and distance from home to vendor.

## Project structure

```
data/        # banking_fraud.db (not included)
notebooks/   # 01 extraction/split, 02 EDA, 03 features, 04 modeling
sql/         # flat table SQL
src/         # split, features, preprocessing, training code
models/      # trained model (model, threshold, columns)
```

## How to run

The dataset is synthetic and not included. To run the pipeline, place your own database with the same schema at `data/banking_fraud.db`.

```bash
uv sync
python -c "from src.build_flat_table import build_flat_table; build_flat_table()"
python -m src.train
```

## Limitations

- Synthetic data: fraud patterns are cleaner than in real life, and amount dominates the model.
- Few fraud cases in validation (263) and test (187), so metrics are noisy.
- The threshold reflects an assumed 70% precision target, not a real cost analysis.
- Attributes like immigration status and occupation need a fairness review before any real use.