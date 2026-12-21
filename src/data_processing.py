"""
Data processing and feature engineering for AIS vessel tracking data.
Uses Pandas for cleaning/feature engineering and Polars for fast verification.
Output: data/processed/ais_processed.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometers between coordinates."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def angle_diff(course1, course2):
    """Shortest angular difference between two headings (0 to 180 degrees)."""
    diff = np.abs(course2 - course1) % 360
    return np.where(diff > 180, 360 - diff, diff)


def main():
    raw_path = Path("data/raw/ais_data.csv")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "ais_processed.csv"

    print(f"Loading raw AIS data from {raw_path}...")
    df = pd.read_csv(raw_path, parse_dates=["Timestamp"])

    print(f"Raw records: {len(df)}")

    # 1. Clean data (Pandas)
    df = df.drop_duplicates(subset=["MMSI", "Timestamp"])
    df = df.dropna(subset=["MMSI", "Timestamp", "Latitude", "Longitude", "Speed", "Course"])

    # Validate geographic and speed ranges
    df = df[
        (df["Latitude"].between(-90, 90))
        & (df["Longitude"].between(-180, 180))
        & (df["Speed"] >= 0)
        & (df["Course"].between(0, 360))
    ].copy()

    # Sort by vessel and time
    df = df.sort_values(["MMSI", "Timestamp"]).reset_index(drop=True)

    # 2. Feature engineering per vessel (Pandas)
    grouped = df.groupby("MMSI", sort=False)

    df["Prev_Latitude"] = grouped["Latitude"].shift(1)
    df["Prev_Longitude"] = grouped["Longitude"].shift(1)
    df["Prev_Speed"] = grouped["Speed"].shift(1)
    df["Prev_Course"] = grouped["Course"].shift(1)
    df["Prev_Timestamp"] = grouped["Timestamp"].shift(1)

    # Time difference in minutes
    df["Time_Diff_Min"] = (
        (df["Timestamp"] - df["Prev_Timestamp"]).dt.total_seconds() / 60.0
    ).fillna(0.0)

    # Distance travelled in km
    df["Distance_km"] = haversine_km(
        df["Prev_Latitude"], df["Prev_Longitude"], df["Latitude"], df["Longitude"]
    )
    df["Distance_km"] = df["Distance_km"].fillna(0.0)

    # Speed change (knots)
    df["Speed_Change"] = (df["Speed"] - df["Prev_Speed"]).abs().fillna(0.0)

    # Course / direction change (degrees)
    df["Course_Change"] = angle_diff(df["Prev_Course"], df["Course"])
    df["Course_Change"] = pd.Series(df["Course_Change"]).fillna(0.0)

    # Implied speed from distance and time (knots: 1 km = 0.539957 NM)
    safe_time = df["Time_Diff_Min"].replace(0, np.nan)
    df["Implied_Speed_Knots"] = (df["Distance_km"] * 0.539957) / (safe_time / 60.0)
    df["Implied_Speed_Knots"] = df["Implied_Speed_Knots"].fillna(0.0)

    # Drop helper columns
    df = df.drop(columns=["Prev_Latitude", "Prev_Longitude", "Prev_Speed", "Prev_Course", "Prev_Timestamp"])

    # Save processed data
    df.to_csv(out_path, index=False)
    print(f"Saved processed dataset to {out_path}")
    print(f"Processed records: {len(df)}")

    # 3. Fast verification & summary with Polars
    pl_df = pl.read_csv(out_path)
    summary = pl_df.select([
        pl.len().alias("total_rows"),
        pl.col("MMSI").n_unique().alias("unique_vessels"),
        pl.col("Speed").mean().round(2).alias("avg_speed_knots"),
        pl.col("Course_Change").max().round(2).alias("max_course_change_deg"),
        pl.col("Distance_km").max().round(3).alias("max_distance_km"),
    ])
    print("\nPolars summary:")
    print(summary)


if __name__ == "__main__":
    main()