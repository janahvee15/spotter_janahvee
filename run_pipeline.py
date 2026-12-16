"""End-to-end training, temporal validation, prediction, and scoring pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from src.data import (
    build_city_coords_map,
    build_daily_market_index_map,
    enrich_december_inputs,
    filter_clean_training_rows,
    load_datasets,
)
from src.evaluate import ValidationResult, run_temporal_validation
from src.features import build_features
from src.model import FreightRateEnsemble


def generate_pdf_report(
    report_path: Path,
    results: list[ValidationResult],
    chart_path: Path,
    train_count: int,
    clean_count: int,
    val_count: int,
) -> None:
    """Create a concise 2-page PDF report with validation metrics and December chart."""
    with PdfPages(report_path) as pdf:
        # Page 1: Methodology & Validation Metrics
        fig = plt.figure(figsize=(8.5, 11), dpi=150)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
        ax.axis("off")

        ax.text(
            0.0, 0.97,
            "Spotter ML Assessment — Freight Rate Prediction Report",
            fontsize=15, fontweight="bold", color="#064A56", va="top",
        )
        summary_text = (
            "1. Data Exploration & Quality Fixes\n"
            f"   • Development set: {train_count:,} loads (Jan 1 – Oct 31, 2025); "
            f"Validation set: {val_count:,} loads (Nov 1 – Dec 31, 2025).\n"
            "   • Negative weights: 292 train / 145 val rows had sign-flipped negative weights "
            "(-47,500 to -5,000 lb); fixed via abs(weight).\n"
            "   • Missing values: weight (300 train / 165 val) imputed with training median; "
            "market_index (374 train / 249 val) imputed with daily mean.\n"
            "   • Target outliers: ~1.3% of train rows (670 loads) had corrupted RPM (<1.2 or >4.5 $/mi); "
            f"filtered to {clean_count:,} clean rows for training.\n"
            "   • Unseen cities: validation.csv introduces 8 cities absent from train-test.csv; "
            "modeled via lat/lon, haversine distance, and circuity.\n"
            "   • quote_signal trap: correlation with RPM flips sign across months (+0.99 in Jan/Feb/Jun/Sep, "
            "-0.99 in Apr/May/Jul/Oct, 0.00 in Aug) and is absent from December inputs -> excluded.\n\n"
            "2. Validation Strategy & Target Formulation\n"
            "   • Temporal holdout split: trained on Jan–Aug 2025, evaluated on Sep–Oct 2025 to mirror "
            "future-period generalization to Nov–Dec 2025.\n"
            "   • Target: modeled Rate-Per-Mile (RPM = posted_rate / distance) and multiplied by distance, "
            "with cyclical day-of-week and day-of-year encodings.\n\n"
            "3. Temporal Validation Results (Sep–Oct 2025 Holdout)"
        )
        ax.text(0.0, 0.91, summary_text, fontsize=9.2, va="top", linespacing=1.45, color="#1F2933")

        # Metrics table
        col_labels = ["Model", "All MAE ($)", "All RMSE ($)", "Clean MAE ($)", "Clean RMSE ($)", "Clean R²"]
        table_rows = [
            [
                r.model_name,
                f"{r.all_mae:.2f}",
                f"{r.all_rmse:.2f}",
                f"{r.clean_mae:.2f}",
                f"{r.clean_rmse:.2f}",
                f"{r.clean_r2:.4f}",
            ]
            for r in results
        ]
        table = ax.table(
            cellText=table_rows,
            colLabels=col_labels,
            loc="lower left",
            bbox=[0.0, 0.14, 1.0, 0.22],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        for (row_idx, _), cell in table.get_celld().items():
            if row_idx == 0:
                cell.set_facecolor("#064A56")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#F4F8F9" if row_idx % 2 == 1 else "white")

        ax.text(
            0.0, 0.09,
            "Selected Model: Weighted Ensemble (0.75 ExtraTrees + 0.25 HistGradientBoosting L1) trained on all clean Jan–Oct data.",
            fontsize=9.2, fontweight="bold", color="#064A56", va="top",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: December Chart
        fig2 = plt.figure(figsize=(11, 8.5), dpi=150)
        fig2.patch.set_facecolor("white")
        ax2 = fig2.add_axes([0.05, 0.08, 0.90, 0.84])
        ax2.axis("off")
        ax2.set_title(
            "December 2025 Fixed-Lane Prediction Chart (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb)",
            fontsize=12, fontweight="bold", color="#064A56", pad=12,
        )
        img = mpimg.imread(chart_path)
        ax2.imshow(img)
        pdf.savefig(fig2)
        plt.close(fig2)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    train_df, val_df, template_df, december_df = load_datasets(base_dir)

    print("=== Step 1: Temporal Validation (Train Jan-Aug -> Val Sep-Oct) ===")
    results = run_temporal_validation(train_df, split_date="2025-09-01")
    for r in results:
        print(
            f"{r.model_name:32s} | ALL MAE=${r.all_mae:6.2f} RMSE=${r.all_rmse:6.2f} | "
            f"CLEAN MAE=${r.clean_mae:5.2f} RMSE=${r.clean_rmse:6.2f} MAPE={r.clean_mape:4.2f}% R2={r.clean_r2:.4f}"
        )

    print("\n=== Step 2: Training Final Ensemble on Full Cleaned Development Data ===")
    train_clean = filter_clean_training_rows(train_df)
    weight_median = float(train_clean["weight"].abs().median())
    daily_mi = build_daily_market_index_map(train_df, val_df)
    city_coords = build_city_coords_map(train_df, val_df)

    X_train = build_features(train_clean, daily_market_index=daily_mi, weight_median=weight_median)
    y_train_rpm = train_clean["posted_rate"] / train_clean["distance"]

    model = FreightRateEnsemble(et_weight=0.75, random_state=42)
    model.fit(X_train, y_train_rpm)
    print(f"Trained on {len(train_clean):,} clean rows (out of {len(train_df):,}).")

    print("\n=== Step 3: Generating Validation & December Predictions ===")
    X_val = build_features(val_df, daily_market_index=daily_mi, weight_median=weight_median)
    val_preds = model.predict_rate(X_val, val_df["distance"])
    pred_map = pd.Series(val_preds, index=val_df["load_id"])

    out_val = template_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map).round(2)
    val_out_path = base_dir / "validation_predictions.csv"
    out_val.to_csv(val_out_path, index=False)
    print(f"Saved {val_out_path.name} ({len(out_val):,} rows).")

    dec_enriched = enrich_december_inputs(december_df, city_coords, daily_mi)
    X_dec = build_features(dec_enriched, daily_market_index=daily_mi, weight_median=weight_median)
    dec_preds = model.predict_rate(X_dec, dec_enriched["distance"])

    out_dec = december_df.copy()
    out_dec["predicted_rate"] = dec_preds.round(2)
    dec_out_path = base_dir / "december-chart-inputs.csv"
    out_dec.to_csv(dec_out_path, index=False)
    print(f"Updated {dec_out_path.name} ({len(out_dec):,} rows).")

    print("\n=== Step 4: Running Spotter Scorer ===")
    subprocess.run(
        [
            sys.executable,
            str(base_dir / "score.py"),
            "--predictions",
            str(val_out_path),
            "--december-predictions",
            str(dec_out_path),
            "--output-dir",
            str(base_dir / "scorer_results"),
        ],
        check=True,
    )

    report_path = base_dir / "Spotter_ML_Report.pdf"
    generate_pdf_report(
        report_path=report_path,
        results=results,
        chart_path=base_dir / "scorer_results" / "candidate_december.png",
        train_count=len(train_df),
        clean_count=len(train_clean),
        val_count=len(val_df),
    )
    print(f"Generated PDF report: {report_path.name}")


if __name__ == "__main__":
    main()
