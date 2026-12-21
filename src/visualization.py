"""
Create an interactive Folium map showing vessel tracks, normal positions,
and flagged anomalous movements.

Output: results/vessel_map.html
"""

from pathlib import Path
import pandas as pd
import folium


def main():
    input_path = Path("data/processed/ais_anomalies.csv")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    map_path = results_dir / "vessel_map.html"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing anomaly results: {input_path}. Run anomaly_detection.py first."
        )

    df = pd.read_csv(input_path)

    center_lat = df["Latitude"].mean()
    center_lon = df["Longitude"].mean()

    # Create base map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles="OpenStreetMap")

    # Layer groups
    normal_layer = folium.FeatureGroup(name="Normal Vessel Movements")
    anomaly_layer = folium.FeatureGroup(name="Unusual / Flagged Movements")
    route_layer = folium.FeatureGroup(name="Vessel Routes")

    # 1. Draw vessel routes lightly
    for mmsi, group in df.groupby("MMSI"):
        coords = group[["Latitude", "Longitude"]].values.tolist()
        if len(coords) > 1:
            folium.PolyLine(
                locations=coords,
                color="#3388ff",
                weight=1.2,
                opacity=0.35,
                tooltip=f"MMSI: {mmsi}",
            ).add_to(route_layer)

    # 2. Plot normal vs anomaly points
    for _, row in df.iterrows():
        lat = row["Latitude"]
        lon = row["Longitude"]
        mmsi = int(row["MMSI"])
        speed = row["Speed"]
        course = row["Course"]
        score = row["Relative_Anomaly_Score"]

        popup_text = (
            f"<b>MMSI:</b> {mmsi}<br>"
            f"<b>Time:</b> {row['Timestamp']}<br>"
            f"<b>Speed:</b> {speed:.2f} kn<br>"
            f"<b>Course:</b> {course:.1f}°<br>"
            f"<b>Course Change:</b> {row['Course_Change']:.1f}°<br>"
            f"<b>Anomaly Score (relative):</b> {score:.3f}"
        )

        if int(row["Predicted_Anomaly"]) == 1:
            folium.CircleMarker(
                location=[lat, lon],
                radius=6,
                color="#cc0000",
                fill=True,
                fill_color="#ff3333",
                fill_opacity=0.9,
                popup=folium.Popup(popup_text, max_width=260),
                tooltip=f"ANOMALY | MMSI {mmsi}",
            ).add_to(anomaly_layer)
        else:
            folium.CircleMarker(
                location=[lat, lon],
                radius=2.5,
                color="#1f77b4",
                fill=True,
                fill_color="#3388ff",
                fill_opacity=0.6,
                popup=folium.Popup(popup_text, max_width=260),
                tooltip=f"Normal | MMSI {mmsi}",
            ).add_to(normal_layer)

    route_layer.add_to(m)
    normal_layer.add_to(m)
    anomaly_layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    m.save(str(map_path))
    print(f"Interactive vessel map saved to: {map_path}")
    print(f"Total points plotted: {len(df)}")
    print(f"Flagged anomalies on map: {int(df['Predicted_Anomaly'].sum())}")


if __name__ == "__main__":
    main()