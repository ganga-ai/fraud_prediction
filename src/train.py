import sqlite3
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix

from src.split import add_timestamp, time_split
from src.features import add_static_features, add_behavioral_features
from src.config import NUMERIC, BINARY, CATEGORICAL, TARGET
from src.preprocess import build_preprocessor

THRESHOLD = 0.821  # chosen on validation

def main(db_path="data/banking_fraud.db", model_path="models/fraud_model.joblib"):
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM flat_transactions", conn)

    df = add_behavioral_features(add_static_features(add_timestamp(df)))
    train, val, test = time_split(df)
    cols = NUMERIC + BINARY + CATEGORICAL

    model = Pipeline([
        ("pre", build_preprocessor(scale=False)),
        ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
    ])
    model.fit(train[cols], train[TARGET])

    p = model.predict_proba(test[cols])[:, 1]
    print("Test PR-AUC:", round(average_precision_score(test[TARGET], p), 4))
    print(confusion_matrix(test[TARGET], (p >= THRESHOLD).astype(int)))

    joblib.dump({"model": model, "threshold": THRESHOLD, "columns": cols}, model_path)

if __name__ == "__main__":
    main()