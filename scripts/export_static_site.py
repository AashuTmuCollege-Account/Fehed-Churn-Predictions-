"""
Exports static GitHub Pages bundle (docs/) and real dataset/model charts (assets/)
so the full Customer Churn Intelligence web app runs live on GitHub Pages
without needing a Python backend server.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.database import fetch_watchlist
from app.ml_engine import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    NEUTRAL_BASELINE,
    NUMERIC_FEATURES,
    READABLE_FEATURE_NAMES,
    get_report_and_eda,
    load_model,
)


def generate_readme_charts(report: dict, eda: dict, assets_dir: Path) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.edgecolor"] = "#D2D2D7"
    plt.rcParams["axes.linewidth"] = 0.8

    # 1. Model Comparison Bar Chart (Accuracy, F1, ROC-AUC)
    models = list(report["models"].values())
    names = [m["label"] for m in models]
    acc = [m["accuracy"] * 100 for m in models]
    f1 = [m["f1_score"] * 100 for m in models]
    auc = [m["roc_auc"] * 100 for m in models]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    b1 = ax.bar(x - width, acc, width, label="Accuracy (%)", color="#D2D2D7")
    b2 = ax.bar(x, f1, width, label="F1-Score (%)", color="#0071E3")
    b3 = ax.bar(x + width, auc, width, label="ROC-AUC (%)", color="#1D1D1F")

    ax.set_ylabel("Score (%)", color="#1D1D1F", fontsize=10)
    ax.set_title("Empirical Classifier Benchmark (Holdout Test Set)", color="#1D1D1F", fontsize=13, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, color="#1D1D1F")
    ax.set_ylim(60, 100)
    ax.grid(axis="y", color="#E5E5EA", linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#6E6E73",
            )

    plt.tight_layout()
    plt.savefig(assets_dir / "model-benchmark.png", dpi=180)
    plt.close(fig)

    # 2. EDA Contract & Tenure Churn Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    contracts = eda["by_contract"]
    c_labels = [c["label"] for c in contracts]
    c_rates = [c["churn_rate"] for c in contracts]
    c_colors = ["#D70015" if r > 30 else "#0071E3" if r > 15 else "#248A3D" for r in c_rates]

    ax1.barh(c_labels[::-1], c_rates[::-1], color=c_colors[::-1], height=0.52)
    ax1.set_title("Churn Rate by Contract Type", fontsize=11.5, fontweight="bold", color="#1D1D1F", pad=10)
    ax1.set_xlabel("Churn Rate (%)", fontsize=9.5, color="#6E6E73")
    ax1.set_xlim(0, max(c_rates) * 1.22)
    ax1.grid(axis="x", color="#E5E5EA", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for idx, val in enumerate(c_rates[::-1]):
        ax1.text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=9, fontweight="bold", color="#1D1D1F")

    tenures = eda["by_tenure"]
    t_labels = [t["label"] for t in tenures]
    t_rates = [t["churn_rate"] for t in tenures]
    ax2.plot(t_labels, t_rates, marker="o", linewidth=2.4, markersize=7, color="#0071E3")
    ax2.fill_between(range(len(t_labels)), t_rates, color="#0071E3", alpha=0.10)
    ax2.set_title("Tenure Cohort Attrition Curve", fontsize=11.5, fontweight="bold", color="#1D1D1F", pad=10)
    ax2.set_ylabel("Churn Rate (%)", fontsize=9.5, color="#6E6E73")
    ax2.set_ylim(0, max(t_rates) * 1.25)
    ax2.grid(axis="y", color="#E5E5EA", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for idx, val in enumerate(t_rates):
        ax2.text(idx, val + 2.0, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#1D1D1F")

    plt.tight_layout()
    plt.savefig(assets_dir / "eda-insights.png", dpi=180)
    plt.close(fig)


def export_logistic_model_json(out_file: Path) -> None:
    pipe = load_model("logistic_regression")
    prep = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]

    num_pipe = prep.named_transformers_["num"]
    num_imputer = num_pipe.named_steps["imputer"]
    num_scaler = num_pipe.named_steps["scaler"]

    cat_pipe = prep.named_transformers_["cat"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    cat_encoder = cat_pipe.named_steps["encoder"]

    payload = {
        "model_key": "logistic_regression",
        "model_label": "Logistic Regression",
        "numeric_features": NUMERIC_FEATURES,
        "numeric_medians": [float(v) for v in num_imputer.statistics_],
        "numeric_means": [float(v) for v in num_scaler.mean_],
        "numeric_scales": [float(v) for v in num_scaler.scale_],
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_defaults": [str(v) for v in cat_imputer.statistics_],
        "categorical_categories": [
            [str(cat) for cat in cats] for cats in cat_encoder.categories_
        ],
        "coef": [float(w) for w in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
        "neutral_baseline": NEUTRAL_BASELINE,
        "readable_names": READABLE_FEATURE_NAMES,
        "all_features": ALL_FEATURES,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def export_docs_bundle() -> None:
    docs_dir = ROOT / "docs"
    data_dir = docs_dir / "data"
    assets_dir = ROOT / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    report, eda = get_report_and_eda()
    watchlist = fetch_watchlist(limit=100)

    # 1. Generate clean README charts
    generate_readme_charts(report, eda, assets_dir)

    # Copy architecture image if present in project files subfolder
    arch_candidates = list(ROOT.glob("**/WhatsApp Image*.jpeg"))
    if arch_candidates:
        shutil.copy2(arch_candidates[0], assets_dir / "architecture-overview.jpeg")

    # 2. Export JSON data for GitHub Pages static mode
    overview_payload = {
        "report": report,
        "eda": eda,
        "watchlist_summary": watchlist["summary"],
        "recent_predictions": watchlist["recent_predictions"],
    }
    (data_dir / "overview.json").write_text(
        json.dumps(overview_payload, indent=2), encoding="utf-8"
    )
    (data_dir / "watchlist.json").write_text(
        json.dumps(watchlist, indent=2), encoding="utf-8"
    )
    export_logistic_model_json(data_dir / "inference_model.json")

    # Export sample CSV template for static batch scoring
    sample_df = pd.read_csv(DATA_PATH).head(15).drop(columns=["Churn"], errors="ignore")
    sample_df.to_csv(data_dir / "sample_customers_to_score.csv", index=False)

    # 3. Copy frontend files into docs/ with relative paths for GitHub Pages
    static_dir = ROOT / "static"
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    index_html = (
        index_html.replace('href="/static/styles.css"', 'href="./styles.css"')
        .replace('src="/static/app.js"', 'src="./app.js"')
        .replace('href="/api/batch-template"', 'href="./data/sample_customers_to_score.csv" download="sample_customers_to_score.csv"')
    )
    (docs_dir / "index.html").write_text(index_html, encoding="utf-8")
    shutil.copy2(static_dir / "styles.css", docs_dir / "styles.css")
    shutil.copy2(static_dir / "app.js", docs_dir / "app.js")
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    print(f"Exported GitHub Pages static site to {docs_dir}")
    print(f"Generated visual assets in {assets_dir}")


if __name__ == "__main__":
    export_docs_bundle()
