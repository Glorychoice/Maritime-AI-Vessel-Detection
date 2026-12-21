"""
Evaluate Isolation Forest anomaly detection performance against benchmark labels.
Generates:
  - results/evaluation_metrics.txt
  - results/evaluation_report.png
"""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def main():
    input_path = Path("data/processed/ais_anomalies.csv")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing anomaly results: {input_path}. Run anomaly_detection.py first."
        )

    df = pd.read_csv(input_path)

    if "Injected_Anomaly" not in df.columns:
        print("No ground-truth label column (Injected_Anomaly) found. Skipping supervised metrics.")
        return

    y_true = df["Injected_Anomaly"].astype(int)
    y_pred = df["Predicted_Anomaly"].astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # Save text report
    metrics_text = f"""MODEL EVALUATION REPORT
=======================
Total records evaluated: {len(df)}
Ground-truth anomalies: {int(y_true.sum())}
Predicted anomalies: {int(y_pred.sum())}

Metrics (Anomaly class = 1):
- Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)
- Precision: {precision:.4f} ({precision*100:.2f}%)
- Recall   : {recall:.4f} ({recall*100:.2f}%)
- F1-score : {f1:.4f} ({f1*100:.2f}%)

Confusion Matrix:
- True Negatives  (TN): {tn}
- False Positives (FP): {fp}
- False Negatives (FN): {fn}
- True Positives  (TP): {tp}

Note: Isolation Forest anomaly scores are relative outlier scores,
not calibrated probabilities.
"""
    txt_path = results_dir / "evaluation_metrics.txt"
    txt_path.write_text(metrics_text, encoding="utf-8")
    print(metrics_text)
    print(f"Saved text report to: {txt_path}")

    # Create evaluation figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Metrics bar chart
    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    metric_values = [accuracy, precision, recall, f1]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    bars = axes[0].bar(metric_names, metric_values, color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Model Evaluation Metrics")
    axes[0].set_ylabel("Score")
    for bar, val in zip(bars, metric_values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # Plot 2: Anomaly score distribution
    normal_scores = df.loc[df["Predicted_Anomaly"] == 0, "Anomaly_Score"]
    anomaly_scores = df.loc[df["Predicted_Anomaly"] == 1, "Anomaly_Score"]

    axes[1].hist(normal_scores, bins=30, alpha=0.7, label="Normal", color="#4C72B0")
    axes[1].hist(anomaly_scores, bins=15, alpha=0.8, label="Flagged Anomaly", color="#C44E52")
    axes[1].set_title("Isolation Forest Anomaly Score Distribution")
    axes[1].set_xlabel("Anomaly Score")
    axes[1].set_ylabel("Record Count")
    axes[1].legend()

    plt.tight_layout()
    chart_path = results_dir / "evaluation_report.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved evaluation chart to: {chart_path}")


if __name__ == "__main__":
    main()