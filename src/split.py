import pandas as pd

def add_timestamp(df):
    df = df.copy()
    df["txn_ts"] = pd.to_datetime(df["transaction_date"] + " " + df["transaction_time"])
    return df.sort_values("txn_ts").reset_index(drop=True)

def time_split(df, train_frac=0.70, val_frac=0.15):
    n = len(df)
    i, j = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:i], df.iloc[i:j], df.iloc[j:]