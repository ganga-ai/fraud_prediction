import sqlite3
import pandas as pd
from pathlib import Path

def main(db_path="data/banking_fraud.db", out_dir="data/demo", n_fraud=15, n_total=100, seed=42):
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM flat_transactions", conn)
        vendors = pd.read_sql_query("""
            SELECT v.vendor_id, v.vendor_name, v.vendor_category, v.vendor_type,
                   l.city AS vendor_city, l.country AS vendor_country,
                   l.latitude AS vendor_lat, l.longitude AS vendor_lon
            FROM vendor v LEFT JOIN location l ON l.location_id = v.location_id
        """, conn)

    fraud_ids = df.loc[df["is_fraud"] == 1, "customer_id"].drop_duplicates()
    fraud_pick = fraud_ids.sample(n_fraud, random_state=seed)

    others = df.loc[~df["customer_id"].isin(fraud_ids), "customer_id"].drop_duplicates()
    other_pick = others.sample(n_total - n_fraud, random_state=seed)

    demo = df[df["customer_id"].isin(pd.concat([fraud_pick, other_pick]))]

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    demo.to_csv(f"{out_dir}/demo_transactions.csv", index=False)
    vendors.to_csv(f"{out_dir}/vendors.csv", index=False)
    print(demo["customer_id"].nunique(), "customers,", len(demo), "rows,", demo["is_fraud"].sum(), "frauds")

if __name__ == "__main__":
    main()