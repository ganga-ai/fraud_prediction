import numpy as np
import pandas as pd

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def add_static_features(df):
    df = df.copy()
    hour = df["txn_ts"].dt.hour

    df["abs_amount"] = df["amount"].abs()
    df["log_abs_amount"] = np.log1p(df["abs_amount"])
    df["is_outflow"] = (df["amount"] < 0).astype(int)
    df["hour"] = hour
    df["is_night"] = (hour <= 5).astype(int)
    df["is_new_account"] = (df["account_tenure_days"] < 400).astype(int)
    df["balance_after_missing"] = df["balance_after"].isna().astype(int)
    df["credit_limit_missing"] = df["credit_limit"].isna().astype(int)
    df["is_foreign"] = (df["transaction_country"] != "Canada").astype(int)
    df["is_unknown_country"] = (df["transaction_country"] == "Unknown").astype(int)
    df["is_online_vendor"] = (df["vendor_type"] == "Online").astype(int)

    df["dist_home_to_vendor_km"] = haversine_km(
    df["customer_lat"], df["customer_lon"], df["vendor_lat"], df["vendor_lon"]).where(df["vendor_type"] == "Physical")
    
    return df

def add_behavioral_features(df):
    df = df.sort_values("txn_ts").reset_index(drop=True).copy()
    g = df.groupby("customer_id")

    n_prev = g.cumcount()
    df["cust_txn_count_so_far"] = n_prev

    prev_sum = g["abs_amount"].cumsum() - df["abs_amount"]
    df["amount_vs_cust_avg"] = df["abs_amount"] / (prev_sum / n_prev.replace(0, np.nan))

    df["secs_since_last_txn"] = g["txn_ts"].diff().dt.total_seconds()

    has_history = n_prev > 0
    df["is_new_country"] = (has_history & ~df.duplicated(["customer_id", "transaction_country"])).astype(int)
    df["is_new_vendor"] = (has_history & df["vendor_id"].notna()
                           & ~df.duplicated(["customer_id", "vendor_id"])).astype(int)

    tmp = df.sort_values(["customer_id", "txn_ts"])
    for w, name in [("1h", "txn_count_1h"), ("24h", "txn_count_24h")]:
        r = tmp.groupby("customer_id").rolling(w, on="txn_ts", closed="left")["amount"].count()
        df.loc[tmp.index, name] = r.to_numpy()

    df[["txn_count_1h", "txn_count_24h"]] = df[["txn_count_1h", "txn_count_24h"]].fillna(0)
    return df