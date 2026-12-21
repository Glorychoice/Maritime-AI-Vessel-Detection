"""
Generate a realistic synthetic AIS vessel tracking dataset for the
Maritime AI Vessel Behaviour Detection project.

Output: data/raw/ais_data.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility
rng = np.random.default_rng(42)

n_vessels = 25
points_per_vessel = 80
dt_minutes = 10

rows = []

# Base region: North Sea / coastal shipping area
base_lat = 51.95
base_lon = 4.10

for vessel_idx in range(n_vessels):
    mmsi = 200000000 + vessel_idx * 1111

    # Normal vessel start position
    lat = base_lat + rng.uniform(-0.35, 0.35)
    lon = base_lon + rng.uniform(-0.55, 0.55)

    # Normal vessel speed (knots) and course (degrees)
    speed = rng.uniform(8.0, 15.0)
    course = rng.uniform(0, 360)

    # Decide if this vessel will experience some anomaly events
    is_anomalous_vessel = vessel_idx % 5 == 0
    anomaly_points = set()
    if is_anomalous_vessel:
        anomaly_points = set(rng.choice(range(10, points_per_vessel - 5), size=4, replace=False))

    start_time = pd.Timestamp("2026-01-01 08:00:00") + pd.Timedelta(minutes=15 * vessel_idx)

    for step in range(points_per_vessel):
        timestamp = start_time + pd.Timedelta(minutes=dt_minutes * step)

        # Normal gradual movement
        course += rng.normal(0, 1.5)
        course = course % 360
        speed = np.clip(speed + rng.normal(0, 0.4), 6.0, 18.0)

        # Convert speed (knots) and 10 min to approx degrees
        dist_deg = (speed * 10 / 60) * 0.016667
        rad = np.deg2rad(course)
        lat += dist_deg * np.cos(rad)
        lon += (dist_deg * np.sin(rad)) / np.cos(np.deg2rad(lat))

        current_speed = speed
        current_course = course % 360
        is_anomaly = 0

        # Apply anomaly types at selected steps
        if step in anomaly_points:
            is_anomaly = 1
            anomaly_type = rng.choice(["sudden_turn", "speed_spike", "loitering", "slow_drift"])

            if anomaly_type == "sudden_turn":
                current_course = (current_course + rng.uniform(100, 220)) % 360
            elif anomaly_type == "speed_spike":
                current_speed = rng.uniform(28.0, 42.0)
            elif anomaly_type == "loitering":
                current_speed = rng.uniform(0.0, 0.3)
                if step + 1 < points_per_vessel:
                    anomaly_points.add(step + 1)
            elif anomaly_type == "slow_drift":
                current_speed = rng.uniform(0.2, 1.5)

        rows.append({
            "MMSI": mmsi,
            "Timestamp": timestamp,
            "Latitude": round(lat, 6),
            "Longitude": round(lon, 6),
            "Speed": round(float(current_speed), 2),
            "Course": round(float(current_course), 1),
            "Injected_Anomaly": is_anomaly
        })

# Create output folder if needed
Path("data/raw").mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(rows)
output_path = Path("data/raw/ais_data.csv")
df.to_csv(output_path, index=False)

print(f"Dataset generated successfully: {output_path}")
print(f"Total rows: {len(df)}")
print(f"Unique vessels: {df['MMSI'].nunique()}")
print(f"Injected anomalies: {df['Injected_Anomaly'].sum()} ({df['Injected_Anomaly'].mean()*100:.2f}%)")
print("\nFirst 5 rows:")
print(df.head())