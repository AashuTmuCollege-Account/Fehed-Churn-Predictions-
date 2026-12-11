-- Customer Churn Intelligence SQLite Schema
-- Stores scored customer predictions, watchlist accounts, retention actions, and model training runs.

CREATE TABLE IF NOT EXISTS customers_watchlist (
    customer_id TEXT PRIMARY KEY,
    gender TEXT NOT NULL,
    senior_citizen INTEGER NOT NULL,
    partner TEXT NOT NULL,
    dependents TEXT NOT NULL,
    tenure INTEGER NOT NULL,
    phone_service TEXT NOT NULL,
    multiple_lines TEXT NOT NULL,
    internet_service TEXT NOT NULL,
    online_security TEXT NOT NULL,
    online_backup TEXT NOT NULL,
    device_protection TEXT NOT NULL,
    tech_support TEXT NOT NULL,
    streaming_tv TEXT NOT NULL,
    streaming_movies TEXT NOT NULL,
    contract TEXT NOT NULL,
    paperless_billing TEXT NOT NULL,
    payment_method TEXT NOT NULL,
    monthly_charges REAL NOT NULL,
    total_charges REAL NOT NULL,
    churn_probability REAL NOT NULL,
    predicted_churn INTEGER NOT NULL,
    risk_tier TEXT NOT NULL,
    model_used TEXT NOT NULL,
    retention_status TEXT NOT NULL DEFAULT 'Open',
    retention_action TEXT DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    churn_probability REAL NOT NULL,
    predicted_label TEXT NOT NULL,
    risk_tier TEXT NOT NULL,
    monthly_charges REAL NOT NULL,
    tenure INTEGER NOT NULL,
    contract TEXT NOT NULL,
    top_driver TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp TEXT NOT NULL,
    dataset_rows INTEGER NOT NULL,
    cleaned_rows INTEGER NOT NULL,
    duplicates_removed INTEGER NOT NULL,
    missing_imputed INTEGER NOT NULL,
    test_size REAL NOT NULL,
    best_model TEXT NOT NULL,
    best_f1 REAL NOT NULL,
    best_roc_auc REAL NOT NULL
);
