import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.split import add_timestamp, time_split
from src.features import add_static_features, add_behavioral_features
from src.config import TARGET


def main(db_path="data/banking_fraud.db", model_path="models/fraud_model.joblib", out="artifacts"):
    Path(out).mkdir(exist_ok=True)
    bundle = joblib.load(model_path)
    model, cols, thr = bundle["model"], bundle["columns"], bundle["threshold"]

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM flat_transactions", conn)
    df = add_behavioral_features(add_static_features(add_timestamp(df)))
    train, val, test = time_split(df)

    # scores on validation and test (for PR curve, threshold slider, confusion matrix)
    for name, d in [("val", val), ("test", test)]:
        pd.DataFrame({
            "y": d[TARGET].to_numpy(),
            "p": model.predict_proba(d[cols])[:, 1],
        }).to_csv(f"{out}/scores_{name}.csv", index=False)

    # PR curve (validation)
    s = pd.read_csv(f"{out}/scores_val.csv")
    prec, rec, _ = precision_recall_curve(s["y"], s["p"])
    step = max(1, len(prec) // 500)
    pd.DataFrame({"precision": prec[::step], "recall": rec[::step]}).to_csv(f"{out}/pr_curve.csv", index=False)

    # permutation importance (validation)
    r = permutation_importance(model, val[cols], val[TARGET], scoring="average_precision",
                               n_repeats=5, random_state=42, n_jobs=-1)
    pd.Series(r.importances_mean, index=cols).sort_values(ascending=False).head(15) \
        .rename("importance").to_csv(f"{out}/importance.csv")

    # EDA fraud rates (train only)
    train = train.copy()
    eda = []
    for c in ["transaction_category_name", "vendor_category", "transaction_country", "hour"]:
        g = train.groupby(c, dropna=False)[TARGET].agg(["count", "sum", "mean"]).reset_index()
        g.columns = ["value", "count", "frauds", "fraud_rate"]
        g.insert(0, "feature", c)
        g["value"] = g["value"].astype(str)
        eda.append(g)
    pd.concat(eda).to_csv(f"{out}/eda_rates.csv", index=False)

    # summary metrics
    summary = {
        "threshold": thr,
        "val_pr_auc": average_precision_score(val[TARGET], model.predict_proba(val[cols])[:, 1]),
        "test_pr_auc": average_precision_score(test[TARGET], model.predict_proba(test[cols])[:, 1]),
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
    }
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)
    print(summary)


if __name__ == "__main__":
    main()