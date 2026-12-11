"""End-to-end verification of ML pipeline, SQLite store, and Flask endpoints."""

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.server import app, bootstrap


def run_verification() -> None:
    bootstrap()
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200 and b"Churn Intelligence" in r_home.data, "Home failed"

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200, "Overview failed"
    ov = r_ov.get_json()
    print("Audit:", ov["report"]["audit"])
    print("Best model:", ov["report"]["best_model"])
    for k, m in ov["report"]["models"].items():
        print(
            f"  {k}: Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} "
            f"Rec={m['recall']:.4f} F1={m['f1_score']:.4f} AUC={m['roc_auc']:.4f}"
        )

    r_pred = client.post(
        "/api/predict",
        json={
            "model_key": ov["report"]["best_model"],
            "save_to_watchlist": True,
            "customer": {
                "customerID": "VERIFY-001",
                "tenure": 2,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 91.0,
            },
        },
    )
    assert r_pred.status_code == 200, f"Predict failed: {r_pred.data}"
    pred = r_pred.get_json()
    print(
        "Prediction VERIFY-001:",
        pred["churn_probability"],
        pred["risk_tier"],
        "Drivers:",
        len(pred["drivers"]),
        "Offers:",
        len(pred["retention_offers"]),
    )

    r_act = client.post(
        "/api/watchlist/action",
        json={
            "customer_id": "VERIFY-001",
            "retention_status": "Retained",
            "retention_action": "Applied 1-year loyalty credit",
        },
    )
    assert r_act.status_code == 200, f"Action failed: {r_act.data}"

    r_wl = client.get("/api/watchlist?risk=All")
    assert r_wl.status_code == 200
    print("Watchlist summary:", r_wl.get_json()["summary"])

    r_tpl = client.get("/api/batch-template")
    assert r_tpl.status_code == 200
    r_batch = client.post(
        "/api/batch-score",
        data={
            "model_key": "random_forest",
            "file": (io.BytesIO(r_tpl.data), "sample.csv"),
        },
        content_type="multipart/form-data",
    )
    assert r_batch.status_code == 200, f"Batch failed: {r_batch.data}"
    print("Batch summary:", r_batch.get_json()["summary"])
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    run_verification()
