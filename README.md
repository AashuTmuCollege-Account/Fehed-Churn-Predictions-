# Customer Churn Intelligence

A full-stack Machine Learning & Customer Retention platform built with **Python**, **Scikit-learn**, **Flask**, **SQLite**, and **HTML5 / CSS3 / JavaScript** with an Apple-inspired light & dark interface (`₹` Indian Rupee support).

**Live Interactive Showcase (No Computer / Server Needed):**
[https://aashutmucollege-account.github.io/Fehed-Churn-Predictions-/](https://aashutmucollege-account.github.io/Fehed-Churn-Predictions-/)

> Academic & Applied ML Implementation based on *"Customer Churn Prediction: A Machine Learning Based Approach for Predicting Customer Attrition"* — **Mohd Fehad** (`TCA2468348`), BCA 5th Semester, Teerthanker Mahaveer University (TMU).

---

## System Architecture

![Customer Churn Prediction Workflow](assets/architecture-overview.jpeg)

---

## Measured Model Benchmarks (Holdout Test Set)

All four classifiers are evaluated on an identical stratified **80 / 20** split (`5,623` train / `1,406` test) with `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` fitted strictly on training folds to prevent data leakage.

| Model | Role | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Optimal Baseline | **86.06%** | **76.67%** | 79.13% | **0.7788** | **0.9193** |
| **Random Forest** | Bagged Ensemble | 85.42% | 75.61% | 78.21% | 0.7689 | 0.9148 |
| **Gradient Boosting** | HistGradientBoosting | 85.28% | 74.95% | 78.90% | 0.7687 | 0.9085 |
| **Decision Tree** | Rule-Based Classifier | 83.64% | 70.12% | **82.34%** | 0.7574 | 0.8972 |

![Empirical Classifier Benchmark](assets/model-benchmark.png)

---

## Exploratory Data Analysis Insights

- **Data Sanitization Audit**: Inspected `7,043` raw telecom customer records → removed `14` duplicate rows and imputed `11` missing `TotalCharges` values inside the training pipeline (`7,029` cleaned records).
- **Contract & Tenure Drivers**: Month-to-month contracts and early-tenure customers (`0–12 months`) account for the sharpest churn concentration.

![EDA Insights](assets/eda-insights.png)

---

## Key Features

- **Live Customer Risk Predictor & Local Explainability (XAI)**: Real-time churn probability gauge, risk tier (`Low` / `Moderate` / `High` / `Critical`), annualized revenue at risk (`₹`), and signed per-feature impact attributions.
- **What-If Retention Offer Simulator**: Evaluates concrete retention offers (Annual Contract + 12% Credit, Security & Tech Support Bundle, Auto-Pay + ₹5 Rebate) directly against the trained model.
- **Confusion Matrix & Threshold Explorer**: Interactive probability threshold slider (`0.20`–`0.80`), ROC curve comparison, and global driver weights.
- **Retention CRM Watchlist**: Searchable customer queue with retention status & action tracking (SQLite locally; browser `localStorage` in GitHub Pages live mode).
- **Batch CSV Scoring**: Upload customer CSV exports, score every row, and download prioritized retention lists.
- **Light & Dark Mode**: Apple-style light and OLED dark appearance with persistent toggle.

---

## Project Structure

```text
├── app/                     # Flask REST API, SQLite layer & ML pipeline
├── assets/                  # Architecture diagram & generated benchmark charts
├── data/                    # Telecom churn dataset & SQLite store
├── docs/                    # Self-contained static build for GitHub Pages
├── models/                  # Trained scikit-learn pipelines & JSON reports
├── scripts/                 # Dataset generator & GitHub Pages static exporter
├── sql/                     # Relational SQLite schema
├── static/                  # HTML5 / CSS3 / Vanilla JS frontend
├── tests/                   # End-to-end API & pipeline verification
├── requirements.txt         # Python dependencies
└── run.py                   # Local Flask server entry point
```

---

## Run Locally (Python + Flask + SQLite)

```bash
git clone https://github.com/AashuTmuCollege-Account/Fehed-Churn-Predictions-.git
cd Fehed-Churn-Predictions-
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:5050` in your browser.
