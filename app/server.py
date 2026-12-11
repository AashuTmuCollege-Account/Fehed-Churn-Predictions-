"""
Flask Web Server & REST API for Customer Churn Intelligence.
Serves the Apple-style HTML/CSS/JS frontend and exposes real-time ML inference,
EDA data, model benchmarking, batch CSV scoring, and SQLite retention CRM endpoints.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory

from app.database import (
    fetch_watchlist,
    log_model_run,
    log_prediction,
    seed_watchlist_if_empty,
    update_retention_action,
)
from app.ml_engine import (
    DATA_PATH,
    get_report_and_eda,
    predict_customer,
    score_batch_dataframe,
    train_all_models,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")


def bootstrap() -> None:
    report, _ = get_report_and_eda()
    seed_watchlist_if_empty(report.get("best_model", "logistic_regression"))


@app.route("/")
def index() -> Response:
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/api/overview", methods=["GET"])
def api_overview() -> Response:
    report, eda = get_report_and_eda()
    watchlist = fetch_watchlist(limit=25)
    return jsonify(
        {
            "report": report,
            "eda": eda,
            "watchlist_summary": watchlist["summary"],
            "recent_predictions": watchlist["recent_predictions"],
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict() -> tuple[Response, int] | Response:
    data = request.get_json(silent=True) or {}
    model_key = str(data.get("model_key", "logistic_regression"))
    save_flag = bool(data.get("save_to_watchlist", True))
    payload = data.get("customer", data)

    try:
        result = predict_customer(payload, model_key=model_key)
        log_prediction(payload, result, save_to_watchlist=save_flag)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 400


@app.route("/api/retrain", methods=["POST"])
def api_retrain() -> tuple[Response, int] | Response:
    try:
        test_size = 0.20
        csv_path = None
        if request.content_type and "multipart/form-data" in request.content_type:
            test_size = float(request.form.get("test_size", 0.20))
            file = request.files.get("file")
            if file and file.filename:
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                saved = UPLOAD_DIR / "custom_training_dataset.csv"
                file.save(saved)
                csv_path = saved
        else:
            body = request.get_json(silent=True) or {}
            test_size = float(body.get("test_size", 0.20))

        test_size = min(max(test_size, 0.10), 0.40)
        report = train_all_models(csv_path=csv_path, test_size=test_size)
        log_model_run(report)
        _, eda = get_report_and_eda()
        return jsonify({"report": report, "eda": eda})
    except Exception as exc:
        return jsonify({"error": f"Retraining failed: {exc}"}), 400


@app.route("/api/batch-template", methods=["GET"])
def api_batch_template() -> Response:
    df = pd.read_csv(DATA_PATH).head(15).drop(columns=["Churn"], errors="ignore")
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    return Response(
        csv_buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_customers_to_score.csv"},
    )


@app.route("/api/batch-score", methods=["POST"])
def api_batch_score() -> tuple[Response, int] | Response:
    file = request.files.get("file")
    model_key = str(request.form.get("model_key", "logistic_regression"))
    if not file or not file.filename:
        return jsonify({"error": "Please upload a CSV file."}), 400

    try:
        raw_df = pd.read_csv(file)
        scored_df = score_batch_dataframe(raw_df, model_key=model_key)
        total = int(len(scored_df))
        churn_flagged = int((scored_df["PredictedChurn"] == "Yes").sum())
        mrr_at_risk = round(
            float(
                scored_df.loc[scored_df["PredictedChurn"] == "Yes", "MonthlyCharges"]
                .fillna(0)
                .sum()
            ),
            2,
        )
        preview = (
            scored_df.sort_values("ChurnProbabilityPct", ascending=False)
            .head(50)
            .fillna("")
            .to_dict(orient="records")
        )
        csv_buf = io.StringIO()
        scored_df.to_csv(csv_buf, index=False)
        return jsonify(
            {
                "summary": {
                    "total_scored": total,
                    "churn_flagged": churn_flagged,
                    "churn_rate_pct": round(churn_flagged / max(total, 1) * 100, 1),
                    "mrr_at_risk": mrr_at_risk,
                    "model_used": model_key,
                },
                "rows": preview,
                "csv_content": csv_buf.getvalue(),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Batch scoring failed: {exc}"}), 400


@app.route("/api/watchlist", methods=["GET"])
def api_watchlist() -> Response:
    risk_filter = request.args.get("risk", "All")
    search = request.args.get("q", "")
    data = fetch_watchlist(risk_filter=risk_filter, search=search, limit=100)
    return jsonify(data)


@app.route("/api/watchlist/action", methods=["POST"])
def api_watchlist_action() -> tuple[Response, int] | Response:
    body = request.get_json(silent=True) or {}
    customer_id = str(body.get("customer_id", "")).strip()
    status = str(body.get("retention_status", "Open")).strip()
    action = str(body.get("retention_action", "")).strip()

    if not customer_id:
        return jsonify({"error": "Missing customer_id"}), 400

    updated = update_retention_action(customer_id, status, action)
    if not updated:
        return jsonify({"error": f"Customer {customer_id} not found"}), 404

    return jsonify({"ok": True, "summary": fetch_watchlist(limit=10)["summary"]})


if __name__ == "__main__":
    bootstrap()
    app.run(host="127.0.0.1", port=5050, debug=False)
