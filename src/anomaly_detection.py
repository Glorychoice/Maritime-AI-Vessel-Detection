"""
Train an Isolation Forest anomaly detection model on processed AIS data.
Saves predictions, anomaly scores, and the trained model artifact.
Outputs:
  - data/processed/ais_anomalies.csv
  - results/isolation_forest_model.joblib
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def main():
    input_path = Path("data/processed/ais_processed.csv")
    output_path = Path("data/processed/ais_anomalies.csv")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing processed data: {input_path}. Run data_processing.py first."
        )

    df = pd.read_csv(input_path)
    print(f"Loaded processed dataset: {len(df)} records")

    # Features for anomaly detection
    feature_cols = [
        "Speed",
        "Course_Change",
        "Distance_km",
        "Time_Diff_Min",
        "Speed_Change",
        "Implied_Speed_Knots",
    ]

    X = df[feature_cols].fillna(0.0)

    # Scale features for stable distance calculations
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    # Save the trained model, scaler, and feature list
    model_path = results_dir / "isolation_forest_model.joblib"
    joblib.dump(
        {"model": model, "scaler": scaler, "features": feature_cols},
        model_path,
    )
    print(f"Saved trained model to: {model_path}")

    # Predict: 1 = normal, -1 = anomaly
    raw_pred = model.predict(X_scaled)
    df["Predicted_Anomaly"] = (raw_pred == -1).astype(int)

    # Anomaly score: higher means more unusual
    df["Anomaly_Score"] = -model.score_samples(X_scaled)

    # Normalised relative score (0 to 1) for display (NOT a calibrated probability)
    scores = df["Anomaly_Score"]
    df["Relative_Anomaly_Score"] = (
        (scores - scores.min()) / (scores.max() - scores.min())
    ).round(4)

    # Save output
    df.to_csv(output_path, index=False)

    total = len(df)
    flagged = int(df["Predicted_Anomaly"].sum())
    print("\nIsolation Forest training complete.")
    print(f"Total records: {total}")
    print(f"Flagged anomalies: {flagged} ({flagged / total * 100:.2f}%)")
    print(f"Average anomaly score: {df['Anomaly_Score'].mean():.4f}")
    print(f"Max anomaly score: {df['Anomaly_Score'].max():.4f}")

    if "Injected_Anomaly" in df.columns:
        actual = int(df["Injected_Anomaly"].sum())
        overlap = int(
            ((df["Injected_Anomaly"] == 1) & (df["Predicted_Anomaly"] == 1)).sum()
        )
        print(f"Benchmark ground-truth anomalies: {actual}")
        print(f"Correctly flagged ground-truth anomalies: {overlap}")

    print(f"\nSaved anomaly results to: {output_path}")


if __name__ == "__main__":
    main()