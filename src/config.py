NUMERIC = ["abs_amount", "log_abs_amount", "balance_after", "credit_limit",
           "account_tenure_days", "customer_age", "hour", "amount_vs_cust_avg", "dist_home_to_vendor_km",
           "secs_since_last_txn", "cust_txn_count_so_far", "txn_count_1h", "txn_count_24h"]

BINARY = ["is_outflow", "is_night", "is_new_account", "balance_after_missing",
          "credit_limit_missing", "is_foreign", "is_unknown_country",
          "is_online_vendor", "is_new_country", "is_new_vendor"]

CATEGORICAL = ["transaction_category_name", "vendor_category", "card_type",
               "transaction_country", "immigration_status", "occupation_status"]

TARGET = "is_fraud"