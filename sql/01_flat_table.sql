DROP TABLE IF EXISTS flat_transactions;

CREATE TABLE flat_transactions AS
SELECT
    t.transaction_id,
    t.customer_id,
    t.account_id,
    t.card_id,
    t.vendor_id,
    t.transaction_date,
    t.transaction_time,
    t.transaction_country,
    t.transaction_city,
    t.amount,
    t.balance_after,
    tc.transaction_category_name,

    -- vendor
    v.vendor_category,
    v.vendor_type,
    vl.city     AS vendor_city,
    vl.country  AS vendor_country,
    vl.latitude   AS vendor_lat,
    vl.longitude  AS vendor_lon,
    cl.latitude   AS customer_lat,
    cl.longitude  AS customer_lon,

    -- card
    cd.card_type,
    cd.credit_limit,
    cd.card_status,

    -- account
    ac.account_category_name,
    a.account_status,
    CAST(julianday(t.transaction_date) - julianday(a.date_opened) AS INTEGER) AS account_tenure_days,

    -- customer
    CAST((julianday(t.transaction_date) - julianday(c.date_of_birth)) / 365.25 AS INTEGER) AS customer_age,
    c.gender,
    c.citizenship,
    c.occupation_status,
    c.immigration_status,
    c.account_opening_channel,
    c.id_document_type,
    cl.province AS customer_province,

    -- branch
    b.branch_size,
    b.branch_type,

    -- target
    CASE WHEN f.transaction_id IS NULL THEN 0 ELSE 1 END AS is_fraud

FROM customer_transactions t
LEFT JOIN fraud_transaction f       ON f.transaction_id = t.transaction_id
LEFT JOIN transaction_category tc   ON tc.transaction_category_id = t.transaction_category_id
LEFT JOIN vendor v                  ON v.vendor_id = t.vendor_id
LEFT JOIN location vl               ON vl.location_id = v.location_id
LEFT JOIN card cd                   ON cd.card_id = t.card_id
LEFT JOIN account a                 ON a.account_id = t.account_id
LEFT JOIN account_category ac       ON ac.account_category_id = a.account_category_id
LEFT JOIN customer c                ON c.customer_id = t.customer_id
LEFT JOIN location cl               ON cl.location_id = c.location_id
LEFT JOIN branch b                  ON b.branch_number = t.branch_number;