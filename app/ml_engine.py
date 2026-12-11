"""
Leakage-free Machine Learning Engine for Customer Churn Prediction.
Implements data inspection, sanitization, stratified train/test splitting,
ColumnTransformer preprocessing, 4 classification models, empirical evaluation,
EDA aggregation, batch scoring, and model-agnostic local explainability.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "telco_churn.csv"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics_report.json"
EDA_PATH = MODELS_DIR / "eda_summary.json"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_SPECS = {
    "logistic_regression": {
        "label": "Logistic Regression",
        "role": "Linear Probabilistic Baseline",
        "factory": lambda: LogisticRegression(max_iter=1000, random_state=42),
    },
    "decision_tree": {
        "label": "Decision Tree",
        "role": "Interpretable Rule-Based Classifier",
        "factory": lambda: DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=14, random_state=42
        ),
    },
    "random_forest": {
        "label": "Random Forest",
        "role": "Bagged Decision Tree Ensemble",
        "factory": lambda: RandomForestClassifier(
            n_estimators=180, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
    },
    "gradient_boosting": {
        "label": "Gradient Boosting",
        "role": "HistGradientBoosting (Future Scope)",
        "factory": lambda: HistGradientBoostingClassifier(
            max_iter=150, max_depth=5, learning_rate=0.06, random_state=42
        ),
    },
}

NEUTRAL_BASELINE = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 30,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 58.0,
    "TotalCharges": 1740.0,
}

READABLE_FEATURE_NAMES = {
    "SeniorCitizen": "Senior Citizen",
    "tenure": "Customer Tenure",
    "MonthlyCharges": "Monthly Charges",
    "TotalCharges": "Total Charges",
    "gender": "Gender",
    "Partner": "Partner Status",
    "Dependents": "Dependents",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
}


def inspect_and_clean_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect raw customer churn data, sanitize types, deduplicate, and log audit metrics."""
    raw_rows = int(len(raw_df))
    df = raw_df.copy()

    # Trim whitespace in string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Count exact duplicate rows
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Convert TotalCharges to numeric (blanks become NaN for pipeline median imputation)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    missing_by_col = {
        col: int(df[col].isna().sum()) for col in df.columns if int(df[col].isna().sum()) > 0
    }
    total_missing = int(sum(missing_by_col.values()))

    # Drop rows missing the target variable if Churn exists
    if "Churn" in df.columns:
        df = df[df["Churn"].isin(["Yes", "No"])].reset_index(drop=True)

    audit = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "duplicates_removed": dup_count,
        "missing_values_detected": total_missing,
        "missing_by_column": missing_by_col,
        "imputation_strategy": "Median (fitted strictly on training fold to prevent leakage)",
        "categorical_encoding": "OneHotEncoder(handle_unknown='ignore')",
        "numeric_scaling": "StandardScaler",
    }
    return df, audit


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real empirical EDA statistics and chart series from the cleaned dataset."""
    total = int(len(df))
    churn_yes = int((df["Churn"] == "Yes").sum())
    churn_no = total - churn_yes
    churn_rate = round(churn_yes / max(total, 1) * 100, 2)

    # Contract breakdown
    contract_stats = []
    for c in ["Month-to-month", "One year", "Two year"]:
        sub = df[df["Contract"] == c]
        if len(sub) > 0:
            c_yes = int((sub["Churn"] == "Yes").sum())
            c_no = int((sub["Churn"] == "No").sum())
            contract_stats.append(
                {
                    "label": c,
                    "total": int(len(sub)),
                    "churned": c_yes,
                    "retained": c_no,
                    "churn_rate": round(c_yes / len(sub) * 100, 1),
                }
            )

    # Tenure cohorts
    bins = [-1, 12, 24, 48, 72]
    labels = ["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]
    tenure_series = pd.cut(df["tenure"].fillna(0), bins=bins, labels=labels)
    tenure_stats = []
    for lbl in labels:
        sub = df[tenure_series == lbl]
        if len(sub) > 0:
            c_yes = int((sub["Churn"] == "Yes").sum())
            tenure_stats.append(
                {
                    "label": lbl,
                    "total": int(len(sub)),
                    "churned": c_yes,
                    "churn_rate": round(c_yes / len(sub) * 100, 1),
                    "avg_charges": round(float(sub["MonthlyCharges"].mean()), 2),
                }
            )

    # MonthlyCharges histogram (8 bins)
    charge_edges = np.linspace(15, 120, 8)
    hist_bins = []
    for i in range(len(charge_edges) - 1):
        lo, hi = float(charge_edges[i]), float(charge_edges[i + 1])
        sub = df[(df["MonthlyCharges"] >= lo) & (df["MonthlyCharges"] < hi + (0.01 if i == len(charge_edges) - 2 else 0))]
        hist_bins.append(
            {
                "range": f"₹{int(lo)}-₹{int(hi)}",
                "churned": int((sub["Churn"] == "Yes").sum()),
                "retained": int((sub["Churn"] == "No").sum()),
            }
        )

    # Payment method breakdown
    payment_stats = []
    for pm, sub in df.groupby("PaymentMethod"):
        c_yes = int((sub["Churn"] == "Yes").sum())
        payment_stats.append(
            {
                "label": str(pm),
                "total": int(len(sub)),
                "churned": c_yes,
                "churn_rate": round(c_yes / len(sub) * 100, 1),
            }
        )
    payment_stats.sort(key=lambda x: x["churn_rate"], reverse=True)

    # Internet service breakdown
    internet_stats = []
    for svc in ["Fiber optic", "DSL", "No"]:
        sub = df[df["InternetService"] == svc]
        if len(sub) > 0:
            c_yes = int((sub["Churn"] == "Yes").sum())
            internet_stats.append(
                {
                    "label": svc,
                    "total": int(len(sub)),
                    "churned": c_yes,
                    "churn_rate": round(c_yes / len(sub) * 100, 1),
                }
            )

    mrr_total = round(float(df["MonthlyCharges"].sum()), 2)
    mrr_at_risk = round(float(df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()), 2)

    return {
        "overview": {
            "total_customers": total,
            "churned_customers": churn_yes,
            "retained_customers": churn_no,
            "churn_rate_pct": churn_rate,
            "avg_tenure_months": round(float(df["tenure"].mean()), 1),
            "avg_monthly_charges": round(float(df["MonthlyCharges"].mean()), 2),
            "total_mrr": mrr_total,
            "mrr_churned": mrr_at_risk,
        },
        "by_contract": contract_stats,
        "by_tenure": tenure_stats,
        "monthly_charges_hist": hist_bins,
        "by_payment": payment_stats,
        "by_internet": internet_stats,
    }


def _extract_feature_importance(pipeline: Pipeline, model_key: str) -> list[dict[str, Any]]:
    """Extract normalized global feature importance or coefficient magnitudes."""
    prep: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = list(prep.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        raw_scores = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_scores = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        raw_scores = np.zeros(len(names), dtype=float)

    # Group one-hot encoded columns back to clean readable driver labels
    grouped: dict[str, float] = {}
    for raw_name, score in zip(names, raw_scores):
        clean_name = raw_name.replace("num__", "").replace("cat__", "")
        # Keep specific high-signal category name when one-hot encoded
        if "_" in clean_name:
            base, val = clean_name.split("_", 1)
            display = f"{READABLE_FEATURE_NAMES.get(base, base)}: {val}"
        else:
            display = READABLE_FEATURE_NAMES.get(clean_name, clean_name)
        grouped[display] = grouped.get(display, 0.0) + float(score)

    total_val = sum(grouped.values()) or 1.0
    ranked = sorted(grouped.items(), key=lambda item: item[1], reverse=True)[:10]
    return [
        {"feature": k, "importance_pct": round((v / total_val) * 100, 2)}
        for k, v in ranked
    ]


def _threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for thr in np.round(np.arange(0.20, 0.81, 0.05), 2):
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        rows.append(
            {
                "threshold": float(thr),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    return rows


def train_all_models(
    csv_path: Path | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run the full leakage-free ML pipeline, persist artifacts, and return measured results."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    source_path = csv_path or DATA_PATH
    raw_df = pd.read_csv(source_path)

    df, audit = inspect_and_clean_dataframe(raw_df)
    eda = compute_eda_summary(df)

    X = df[ALL_FEATURES].copy()
    y = (df["Churn"] == "Yes").astype(int).to_numpy()

    # Strict train/test split BEFORE any preprocessing fit
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    audit["train_rows"] = int(len(X_train))
    audit["test_rows"] = int(len(X_test))
    audit["test_size"] = float(test_size)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results: dict[str, Any] = {}
    best_key = ""
    best_score = -1.0

    for key, spec in MODEL_SPECS.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", spec["factory"]()),
            ]
        )
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1", n_jobs=-1)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        sample_idx = np.linspace(0, len(fpr) - 1, min(24, len(fpr)), dtype=int)
        roc_points = [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
            for i in sample_idx
        ]

        f1_val = float(f1_score(y_test, y_pred))
        roc_auc_val = float(roc_auc_score(y_test, y_prob))
        composite = 0.6 * f1_val + 0.4 * roc_auc_val
        if composite > best_score:
            best_score = composite
            best_key = key

        # Extract feature importance (permutation fallback for HistGradientBoosting)
        feat_imp = _extract_feature_importance(pipe, key)
        if not feat_imp or all(item["importance_pct"] == 0 for item in feat_imp):
            # Fast sensitivity-based global importance for HistGradientBoosting
            base_probs = pipe.predict_proba(X_test.iloc[:400])[:, 1]
            sens = {}
            rng = np.random.default_rng(42)
            sample_X = X_test.iloc[:400].copy()
            for col in ALL_FEATURES:
                perm_X = sample_X.copy()
                perm_X[col] = rng.permutation(perm_X[col].to_numpy())
                perm_probs = pipe.predict_proba(perm_X)[:, 1]
                sens[READABLE_FEATURE_NAMES.get(col, col)] = float(
                    np.mean(np.abs(base_probs - perm_probs))
                )
            tot = sum(sens.values()) or 1.0
            feat_imp = [
                {"feature": k, "importance_pct": round(v / tot * 100, 2)}
                for k, v in sorted(sens.items(), key=lambda x: x[1], reverse=True)[:10]
            ]

        joblib.dump(pipe, MODELS_DIR / f"{key}.joblib")

        results[key] = {
            "key": key,
            "label": spec["label"],
            "role": spec["role"],
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1_score": round(f1_val, 4),
            "roc_auc": round(roc_auc_val, 4),
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_std": round(float(cv_f1.std()), 4),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
            "roc_curve": roc_points,
            "threshold_sweep": _threshold_sweep(y_test, y_prob),
            "feature_importance": feat_imp,
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_key,
        "audit": audit,
        "models": results,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(EDA_PATH, "w", encoding="utf-8") as f:
        json.dump(eda, f, indent=2)

    return report


def load_model(model_key: str) -> Pipeline:
    if model_key not in MODEL_SPECS:
        model_key = "logistic_regression"
    model_file = MODELS_DIR / f"{model_key}.joblib"
    if not model_file.exists():
        train_all_models()
    try:
        return joblib.load(model_file)
    except Exception:
        # Rebuild models natively if pickled on a different OS/architecture or scikit-learn version
        train_all_models()
        return joblib.load(model_file)


def get_report_and_eda() -> tuple[dict[str, Any], dict[str, Any]]:
    if not METRICS_PATH.exists() or not EDA_PATH.exists():
        train_all_models()
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)
    with open(EDA_PATH, "r", encoding="utf-8") as f:
        eda = json.load(f)
    return report, eda


def classify_risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "Critical"
    if prob >= 0.50:
        return "High"
    if prob >= 0.30:
        return "Moderate"
    return "Low"


def normalize_customer_payload(payload: dict[str, Any]) -> pd.DataFrame:
    row = {}
    for col in ALL_FEATURES:
        val = payload.get(col, NEUTRAL_BASELINE[col])
        if col in ("tenure", "SeniorCitizen"):
            row[col] = int(float(val)) if val not in (None, "") else int(NEUTRAL_BASELINE[col])
        elif col in ("MonthlyCharges", "TotalCharges"):
            if col == "TotalCharges" and (val is None or str(val).strip() == ""):
                row[col] = float(row.get("tenure", payload.get("tenure", 1))) * float(
                    payload.get("MonthlyCharges", 50.0)
                )
            else:
                row[col] = float(val)
        else:
            row[col] = str(val)
    return pd.DataFrame([row], columns=ALL_FEATURES)


def explain_single_prediction(pipe: Pipeline, customer_df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Model-agnostic local attribution: computes how much each customer feature shifts
    churn probability compared to the neutral reference customer.
    """
    base_prob = float(pipe.predict_proba(customer_df)[0, 1])
    contributions = []

    for col in ALL_FEATURES:
        if customer_df[col].iloc[0] == NEUTRAL_BASELINE[col]:
            continue
        perturbed = customer_df.copy()
        perturbed[col] = NEUTRAL_BASELINE[col]
        if col == "tenure":
            perturbed["TotalCharges"] = float(NEUTRAL_BASELINE["tenure"]) * float(
                customer_df["MonthlyCharges"].iloc[0]
            )
        new_prob = float(pipe.predict_proba(perturbed)[0, 1])
        delta_pct = round((base_prob - new_prob) * 100, 1)
        if abs(delta_pct) >= 0.3:
            val_display = customer_df[col].iloc[0]
            if col == "SeniorCitizen":
                val_display = "Yes" if int(val_display) == 1 else "No"
            elif col in ("MonthlyCharges", "TotalCharges"):
                val_display = f"₹{float(val_display):.2f}"
            elif col == "tenure":
                val_display = f"{int(val_display)} months"

            contributions.append(
                {
                    "feature": READABLE_FEATURE_NAMES.get(col, col),
                    "value": str(val_display),
                    "impact_pct": delta_pct,
                    "direction": "increases_risk" if delta_pct > 0 else "reduces_risk",
                }
            )

    contributions.sort(key=lambda x: abs(x["impact_pct"]), reverse=True)
    return contributions[:6]


def simulate_retention_offers(pipe: Pipeline, customer_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Real-world retention offer simulator using the live trained ML classifier."""
    base_prob = float(pipe.predict_proba(customer_df)[0, 1])
    monthly = float(customer_df["MonthlyCharges"].iloc[0])

    scenarios = []

    # Scenario 1: 1-Year Contract + 12% Loyalty Discount
    s1 = customer_df.copy()
    s1["Contract"] = "One year"
    s1_monthly = round(monthly * 0.88, 2)
    s1["MonthlyCharges"] = s1_monthly
    p1 = float(pipe.predict_proba(s1)[0, 1])
    scenarios.append(
        {
            "id": "annual_discount",
            "title": "One-Year Contract + 12% Loyalty Credit",
            "description": "Locks annual term and reduces monthly bill by 12%.",
            "new_probability": round(p1 * 100, 1),
            "risk_reduction_pct": round((base_prob - p1) * 100, 1),
            "new_monthly_charges": s1_monthly,
            "annual_net_retained": round((1 - p1) * s1_monthly * 12 - (1 - base_prob) * monthly * 12, 2),
        }
    )

    # Scenario 2: Complimentary Tech Support + Online Security Bundle
    s2 = customer_df.copy()
    if s2["InternetService"].iloc[0] != "No":
        s2["TechSupport"] = "Yes"
        s2["OnlineSecurity"] = "Yes"
    p2 = float(pipe.predict_proba(s2)[0, 1])
    scenarios.append(
        {
            "id": "care_bundle",
            "title": "Complimentary Security & Priority Tech Support",
            "description": "Waives add-on fees for 6 months to deepen product stickiness.",
            "new_probability": round(p2 * 100, 1),
            "risk_reduction_pct": round((base_prob - p2) * 100, 1),
            "new_monthly_charges": monthly,
            "annual_net_retained": round((1 - p2) * monthly * 12 - (1 - base_prob) * monthly * 12 - 45.0, 2),
        }
    )

    # Scenario 3: Auto-Pay Migration (₹5/mo credit)
    s3 = customer_df.copy()
    s3["PaymentMethod"] = "Bank transfer (automatic)"
    s3_monthly = round(max(18.0, monthly - 5.0), 2)
    s3["MonthlyCharges"] = s3_monthly
    p3 = float(pipe.predict_proba(s3)[0, 1])
    scenarios.append(
        {
            "id": "autopay_credit",
            "title": "Auto-Pay Enrollment + ₹5 Monthly Rebate",
            "description": "Shifts from manual check payment to frictionless bank autopay.",
            "new_probability": round(p3 * 100, 1),
            "risk_reduction_pct": round((base_prob - p3) * 100, 1),
            "new_monthly_charges": s3_monthly,
            "annual_net_retained": round((1 - p3) * s3_monthly * 12 - (1 - base_prob) * monthly * 12, 2),
        }
    )

    return scenarios


def predict_customer(payload: dict[str, Any], model_key: str = "logistic_regression") -> dict[str, Any]:
    pipe = load_model(model_key)
    customer_df = normalize_customer_payload(payload)
    prob = float(pipe.predict_proba(customer_df)[0, 1])
    pred = int(prob >= 0.50)
    monthly = float(customer_df["MonthlyCharges"].iloc[0])

    drivers = explain_single_prediction(pipe, customer_df)
    offers = simulate_retention_offers(pipe, customer_df)

    return {
        "customer_id": str(payload.get("customerID", "NEW-ACCOUNT")).strip() or "NEW-ACCOUNT",
        "model_used": model_key,
        "model_label": MODEL_SPECS.get(model_key, MODEL_SPECS["logistic_regression"])["label"],
        "churn_probability": round(prob * 100, 2),
        "predicted_churn": pred,
        "predicted_label": "Likely to Churn" if pred == 1 else "Not Likely to Churn",
        "risk_tier": classify_risk_tier(prob),
        "monthly_charges": round(monthly, 2),
        "annual_revenue_at_risk": round(monthly * 12 * prob, 2),
        "drivers": drivers,
        "retention_offers": offers,
    }


def score_batch_dataframe(raw_df: pd.DataFrame, model_key: str = "logistic_regression") -> pd.DataFrame:
    """Score an arbitrary uploaded CSV matching customer attributes."""
    pipe = load_model(model_key)
    df = raw_df.copy()
    if "customerID" not in df.columns:
        df["customerID"] = [f"CUST-{1000 + i}" for i in range(len(df))]

    for col in ALL_FEATURES:
        if col not in df.columns:
            df[col] = NEUTRAL_BASELINE[col]

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    probs = pipe.predict_proba(df[ALL_FEATURES])[:, 1]
    df["ChurnProbabilityPct"] = np.round(probs * 100, 2)
    df["PredictedChurn"] = np.where(probs >= 0.50, "Yes", "No")
    df["RiskTier"] = [classify_risk_tier(float(p)) for p in probs]
    df["AnnualRevenueAtRisk"] = np.round(df["MonthlyCharges"].fillna(0) * 12 * probs, 2)
    return df
