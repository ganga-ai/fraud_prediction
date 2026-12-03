import joblib
import numpy as np
import pandas as pd

from src.split import add_timestamp
from src.features import add_static_features, add_behavioral_features

VENDOR_COLS = ["vendor_category", "vendor_type", "vendor_city", "vendor_country", "vendor_lat", "vendor_lon"]
CARD_COLS = ["card_type", "credit_limit", "card_status"]


def load_assets(model_path="models/fraud_model.joblib",
                txn_path="data/demo/demo_transactions.csv",
                vendor_path="data/demo/vendors.csv"):
    bundle = joblib.load(model_path)
    txns = add_timestamp(pd.read_csv(txn_path))
    vendors = pd.read_csv(vendor_path).set_index("vendor_id")
    return bundle, txns, vendors


def _reasons(r):
    out = []
    if r["amount_vs_cust_avg"] >= 3:
        out.append(f"Amount is {r['amount_vs_cust_avg']:.1f}x this customer's average")
    if r["is_new_country"]:
        out.append("Country never used by this customer before")
    elif r["is_foreign"]:
        out.append("Transaction outside Canada")
    if r["is_new_vendor"]:
        out.append("Vendor never used by this customer before")
    if r["is_night"]:
        out.append("Night-time transaction (0-5am)")
    if r["secs_since_last_txn"] < 8219:
        out.append("Less than ~2.3 hours since the previous transaction")
    if r["dist_home_to_vendor_km"] > 185:
        out.append(f"Vendor is {r['dist_home_to_vendor_km']:,.0f} km from home")
    return out


def score_transaction(customer_id, new_txn, txns, vendors, bundle):
    """new_txn keys: txn_ts (datetime), amount, transaction_category_name,
    transaction_country, and optionally vendor_id, card_id, transaction_city."""
    hist = txns[txns["customer_id"] == customer_id].sort_values("txn_ts")
    last = hist.iloc[-1]
    ts = pd.Timestamp(new_txn["txn_ts"])
    if ts <= last["txn_ts"]:
        raise ValueError(f"Time must be after the last transaction ({last['txn_ts']}).")

    row = last.to_dict()  # carries customer/account attributes
    elapsed_days = (ts - last["txn_ts"]).days
    row.update(
        transaction_id=int(txns["transaction_id"].max()) + 1,
        transaction_date=ts.strftime("%Y-%m-%d"),
        transaction_time=ts.strftime("%H:%M:%S"),
        transaction_country=new_txn["transaction_country"],
        transaction_city=new_txn.get("transaction_city"),
        transaction_category_name=new_txn["transaction_category_name"],
        amount=float(new_txn["amount"]),
        is_fraud=0,
        account_tenure_days=last["account_tenure_days"] + elapsed_days,
        customer_age=int(last["customer_age"] + elapsed_days / 365.25),
        balance_after=(last["balance_after"] + float(new_txn["amount"])
                       if pd.notna(last["balance_after"]) else np.nan),
    )

    vid = new_txn.get("vendor_id")
    row["vendor_id"] = vid
    for c in VENDOR_COLS:
        row[c] = vendors.loc[vid, c] if vid is not None else np.nan

    cid = new_txn.get("card_id")
    row["card_id"] = cid
    card_rows = hist[hist["card_id"] == cid] if cid is not None else hist.iloc[0:0]
    for c in CARD_COLS:
        row[c] = card_rows.iloc[-1][c] if len(card_rows) else np.nan

    df = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
    df = add_behavioral_features(add_static_features(add_timestamp(df)))
    r = df[df["transaction_id"] == row["transaction_id"]].iloc[0]

    prob = float(bundle["model"].predict_proba(df.loc[[r.name], bundle["columns"]])[:, 1][0])
    return {
        "probability": prob,
        "is_fraud": prob >= bundle["threshold"],
        "threshold": bundle["threshold"],
        "reasons": _reasons(r),
    }