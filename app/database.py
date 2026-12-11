"""
SQLite Persistence Layer for Customer Watchlist, Retention Actions,
Prediction Audit Logs, and Model Training Run History.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.ml_engine import (
    ALL_FEATURES,
    DATA_PATH,
    classify_risk_tier,
    inspect_and_clean_dataframe,
    load_model,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "churn_intelligence.db"
SCHEMA_PATH = BASE_DIR / "sql" / "schema.sql"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_database() -> None:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema_sql = f.read()
    with get_connection() as conn:
        conn.executescript(schema_sql)
        conn.commit()


def seed_watchlist_if_empty(best_model_key: str = "logistic_regression", limit: int = 80) -> None:
    """Populate initial SQLite watchlist with real scored customers from the dataset."""
    init_database()
    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM customers_watchlist").fetchone()[0]
        if count > 0:
            return

    raw_df = pd.read_csv(DATA_PATH)
    df, _ = inspect_and_clean_dataframe(raw_df)
    # Fill TotalCharges median for watchlist display consistency
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    pipe = load_model(best_model_key)
    probs = pipe.predict_proba(df[ALL_FEATURES])[:, 1]
    df = df.copy()
    df["prob"] = probs

    # Pick top 55 highest-risk + 25 representative medium/low accounts for realistic CRM view
    high_risk = df.sort_values("prob", ascending=False).head(55)
    others = df[~df.index.isin(high_risk.index)].sample(n=min(25, len(df) - len(high_risk)), random_state=42)
    sample = pd.concat([high_risk, others], ignore_index=True)

    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for _, r in sample.iterrows():
        prob = float(r["prob"])
        tier = classify_risk_tier(prob)
        rows.append(
            (
                str(r["customerID"]),
                str(r["gender"]),
                int(r["SeniorCitizen"]),
                str(r["Partner"]),
                str(r["Dependents"]),
                int(r["tenure"]),
                str(r["PhoneService"]),
                str(r["MultipleLines"]),
                str(r["InternetService"]),
                str(r["OnlineSecurity"]),
                str(r["OnlineBackup"]),
                str(r["DeviceProtection"]),
                str(r["TechSupport"]),
                str(r["StreamingTV"]),
                str(r["StreamingMovies"]),
                str(r["Contract"]),
                str(r["PaperlessBilling"]),
                str(r["PaymentMethod"]),
                round(float(r["MonthlyCharges"]), 2),
                round(float(r["TotalCharges"]), 2),
                round(prob * 100, 2),
                1 if prob >= 0.5 else 0,
                tier,
                best_model_key,
                "Open" if prob >= 0.5 else "Monitoring",
                "",
                now,
            )
        )

    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO customers_watchlist (
                customer_id, gender, senior_citizen, partner, dependents, tenure,
                phone_service, multiple_lines, internet_service, online_security,
                online_backup, device_protection, tech_support, streaming_tv,
                streaming_movies, contract, paperless_billing, payment_method,
                monthly_charges, total_charges, churn_probability, predicted_churn,
                risk_tier, model_used, retention_status, retention_action, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def log_prediction(payload: dict[str, Any], result: dict[str, Any], save_to_watchlist: bool = True) -> None:
    init_database()
    now = datetime.now(timezone.utc).isoformat()
    top_driver = (
        f"{result['drivers'][0]['feature']} ({result['drivers'][0]['impact_pct']:+.1f}%)"
        if result["drivers"]
        else "Baseline profile"
    )
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_history (
                customer_id, model_name, churn_probability, predicted_label,
                risk_tier, monthly_charges, tenure, contract, top_driver, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["customer_id"],
                result["model_label"],
                result["churn_probability"],
                result["predicted_label"],
                result["risk_tier"],
                result["monthly_charges"],
                int(payload.get("tenure", 0)),
                str(payload.get("Contract", "Month-to-month")),
                top_driver,
                now,
            ),
        )
        if save_to_watchlist:
            monthly = float(payload.get("MonthlyCharges", 50.0))
            tenure = int(payload.get("tenure", 0))
            total_charges = payload.get("TotalCharges")
            total_val = float(total_charges) if total_charges not in (None, "") else monthly * tenure
            conn.execute(
                """
                INSERT INTO customers_watchlist (
                    customer_id, gender, senior_citizen, partner, dependents, tenure,
                    phone_service, multiple_lines, internet_service, online_security,
                    online_backup, device_protection, tech_support, streaming_tv,
                    streaming_movies, contract, paperless_billing, payment_method,
                    monthly_charges, total_charges, churn_probability, predicted_churn,
                    risk_tier, model_used, retention_status, retention_action, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(customer_id) DO UPDATE SET
                    tenure=excluded.tenure,
                    contract=excluded.contract,
                    monthly_charges=excluded.monthly_charges,
                    total_charges=excluded.total_charges,
                    churn_probability=excluded.churn_probability,
                    predicted_churn=excluded.predicted_churn,
                    risk_tier=excluded.risk_tier,
                    model_used=excluded.model_used,
                    updated_at=excluded.updated_at
                """,
                (
                    result["customer_id"],
                    str(payload.get("gender", "Female")),
                    int(payload.get("SeniorCitizen", 0)),
                    str(payload.get("Partner", "No")),
                    str(payload.get("Dependents", "No")),
                    tenure,
                    str(payload.get("PhoneService", "Yes")),
                    str(payload.get("MultipleLines", "No")),
                    str(payload.get("InternetService", "Fiber optic")),
                    str(payload.get("OnlineSecurity", "No")),
                    str(payload.get("OnlineBackup", "No")),
                    str(payload.get("DeviceProtection", "No")),
                    str(payload.get("TechSupport", "No")),
                    str(payload.get("StreamingTV", "No")),
                    str(payload.get("StreamingMovies", "No")),
                    str(payload.get("Contract", "Month-to-month")),
                    str(payload.get("PaperlessBilling", "Yes")),
                    str(payload.get("PaymentMethod", "Electronic check")),
                    round(monthly, 2),
                    round(total_val, 2),
                    result["churn_probability"],
                    result["predicted_churn"],
                    result["risk_tier"],
                    result["model_used"],
                    "Open" if result["predicted_churn"] == 1 else "Monitoring",
                    "",
                    now,
                ),
            )
        conn.commit()


def log_model_run(report: dict[str, Any]) -> None:
    init_database()
    best_key = report["best_model"]
    best_metrics = report["models"][best_key]
    audit = report["audit"]
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_runs (
                run_timestamp, dataset_rows, cleaned_rows, duplicates_removed,
                missing_imputed, test_size, best_model, best_f1, best_roc_auc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report["generated_at"],
                audit["raw_rows"],
                audit["cleaned_rows"],
                audit["duplicates_removed"],
                audit["missing_values_detected"],
                audit["test_size"],
                best_metrics["label"],
                best_metrics["f1_score"],
                best_metrics["roc_auc"],
            ),
        )
        conn.commit()


def fetch_watchlist(risk_filter: str = "All", search: str = "", limit: int = 100) -> dict[str, Any]:
    init_database()
    with get_connection() as conn:
        query = "SELECT * FROM customers_watchlist WHERE 1=1"
        params: list[Any] = []
        if risk_filter and risk_filter != "All":
            query += " AND risk_tier = ?"
            params.append(risk_filter)
        if search.strip():
            query += " AND (customer_id LIKE ? OR contract LIKE ? OR internet_service LIKE ?)"
            like = f"%{search.strip()}%"
            params.extend([like, like, like])
        query += " ORDER BY churn_probability DESC LIMIT ?"
        params.append(limit)
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]

        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_accounts,
                SUM(CASE WHEN risk_tier IN ('Critical', 'High') AND retention_status != 'Retained' THEN monthly_charges ELSE 0 END) AS mrr_at_risk,
                SUM(CASE WHEN retention_status = 'Retained' THEN monthly_charges ELSE 0 END) AS mrr_saved,
                SUM(CASE WHEN retention_status = 'Retained' THEN 1 ELSE 0 END) AS accounts_saved,
                SUM(CASE WHEN retention_status = 'Open' AND predicted_churn = 1 THEN 1 ELSE 0 END) AS open_alerts
            FROM customers_watchlist
            """
        ).fetchone()
        history = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM prediction_history ORDER BY id DESC LIMIT 12"
            ).fetchall()
        ]
    return {
        "accounts": rows,
        "summary": {
            "total_accounts": int(summary_row["total_accounts"] or 0),
            "mrr_at_risk": round(float(summary_row["mrr_at_risk"] or 0.0), 2),
            "mrr_saved": round(float(summary_row["mrr_saved"] or 0.0), 2),
            "accounts_saved": int(summary_row["accounts_saved"] or 0),
            "open_alerts": int(summary_row["open_alerts"] or 0),
        },
        "recent_predictions": history,
    }


def update_retention_action(customer_id: str, status: str, action: str) -> bool:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE customers_watchlist
            SET retention_status = ?, retention_action = ?, updated_at = ?
            WHERE customer_id = ?
            """,
            (status, action, now, customer_id),
        )
        conn.commit()
        return cur.rowcount > 0
