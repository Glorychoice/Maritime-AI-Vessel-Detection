"""
Train an Isolation Forest anomaly detection model on processed AIS data.
Outputs predictions and anomaly scores to data/processed/ais_anomalies.csv
"""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def main():
    input_path = Path("data/processed/ais_processed.csv")
    output_path = Path("data/processed/ais_anomalies.csv")

    if not input_path.exists():
        raise FileNotFoundError(f"Missing processed data: {input_path}. Run data_processing.py first.")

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
    # contamination=0.02 approximates ~2% expected anomalies
    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_scaled)

    # Predict: 1 = normal, -1 = anomaly
    raw_pred = model.predict(X_scaled)
    df["Predicted_Anomaly"] = (raw_pred == -1).astype(int)

    # Anomaly score: higher means more unusual
    # score_samples returns negative values; invert so larger = more anomalous
    df["Anomaly_Score"] = -model.score_samples(X_scaled)

    # Normalised relative score (0 to 1) for easier display (NOT a calibrated probability)
    scores = df["Anomaly_Score"]
    df["Relative_Anomaly_Score"] = (
        (scores - scores.min()) / (scores.max() - scores.min())
    ).round(4)

    # Save output
    df.to_csv(output_path, index=False)

    total = len(df)
    flagged = int(df["Predicted_Anomaly"].sum())
    print(f"\nIsolation Forest training complete.")
    print(f"Total records: {total}")
    print(f"Flagged anomalies: {flagged} ({flagged / total * 100:.2f}%)")
    print(f"Average anomaly score: {df['Anomaly_Score'].mean():.4f}")
    print(f"Max anomaly score: {df['Anomaly_Score'].max():.4f}")

    # Quick breakdown if ground truth exists
    if "Injected_Anomaly" in df.columns:
        actual = int(df["Injected_Anomaly"].sum())
        overlap = int(((df["Injected_Anomaly"] == 1) & (df["Predicted_Anomaly"] == 1)).sum())
        print(f"Benchmark ground-truth anomalies: {actual}")
        print(f"Correctly flagged ground-truth anomalies: {overlap}")

    print(f"\nSaved anomaly results to: {output_path}")


if __name__ == "__main__":
    main()