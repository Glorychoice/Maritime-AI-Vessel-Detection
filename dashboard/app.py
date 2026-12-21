"""
Maritime AI Dashboard Generator.
Reads processed anomaly data and builds results/dashboard.html with:
1. Total vessels monitored
2. Normal movement count
3. Unusual movement count
4. Speed and direction summary
5. Geographic locations per vessel
6. Embedded interactive Folium map
"""

from pathlib import Path
import pandas as pd


def main():
    input_path = Path("data/processed/ais_anomalies.csv")
    map_path = Path("results/vessel_map.html")
    output_path = Path("results/dashboard.html")

    if not input_path.exists():
        raise FileNotFoundError("Run anomaly_detection.py first.")

    df = pd.read_csv(input_path)

    total_vessels = int(df["MMSI"].nunique())
    total_records = int(len(df))
    normal_count = int((df["Predicted_Anomaly"] == 0).sum())
    anomaly_count = int((df["Predicted_Anomaly"] == 1).sum())
    avg_speed = df["Speed"].mean()
    avg_course = df["Course"].mean()
    max_speed = df["Speed"].max()

    latest = df.sort_values("Timestamp").groupby("MMSI").last().reset_index()
    vessel_rows_html = ""
    for _, r in latest.iterrows():
        vessel_rows_html += f"""
        <tr>
            <td>{int(r['MMSI'])}</td>
            <td>{r['Timestamp']}</td>
            <td>{r['Latitude']:.4f}</td>
            <td>{r['Longitude']:.4f}</td>
            <td>{r['Speed']:.2f}</td>
            <td>{r['Course']:.1f}&deg;</td>
            <td>{int(r['Predicted_Anomaly'])}</td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Maritime AI Vessel Monitoring Dashboard</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 20px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ color: #38bdf8; }}
  .cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }}
  .card {{ background: #1e293b; padding: 16px 22px; border-radius: 10px; min-width: 180px; border-left: 4px solid #38bdf8; }}
  .card.red {{ border-left-color: #ef4444; }}
  .card.green {{ border-left-color: #22c55e; }}
  .label {{ font-size: 13px; color: #94a3b8; }}
  .value {{ font-size: 26px; font-weight: bold; margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; background: #1e293b; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; }}
  th {{ background: #334155; color: #38bdf8; }}
  iframe {{ width: 100%; height: 600px; border: none; border-radius: 10px; margin-top: 20px; background: white; }}
</style>
</head>
<body>
  <h1>AI-Based Maritime Vessel Behaviour Detection Dashboard</h1>

  <div class="cards">
    <div class="card">
      <div class="label">Total Vessels Monitored</div>
      <div class="value">{total_vessels}</div>
    </div>
    <div class="card green">
      <div class="label">Normal Vessel Movements</div>
      <div class="value">{normal_count}</div>
    </div>
    <div class="card red">
      <div class="label">Unusual Movements Detected</div>
      <div class="value">{anomaly_count}</div>
    </div>
    <div class="card">
      <div class="label">Total Records</div>
      <div class="value">{total_records}</div>
    </div>
    <div class="card">
      <div class="label">Avg Speed / Avg Direction</div>
      <div class="value">{avg_speed:.1f} kn / {avg_course:.0f}&deg;</div>
    </div>
    <div class="card">
      <div class="label">Max Speed</div>
      <div class="value">{max_speed:.1f} kn</div>
    </div>
  </div>

  <h2>Latest Vessel Locations, Speed &amp; Direction</h2>
  <table>
    <thead>
      <tr>
        <th>MMSI</th>
        <th>Latest Timestamp</th>
        <th>Latitude</th>
        <th>Longitude</th>
        <th>Speed (kn)</th>
        <th>Course</th>
        <th>Flagged Anomaly</th>
      </tr>
    </thead>
    <tbody>
      {vessel_rows_html}
    </tbody>
  </table>

  <h2>Interactive Vessel Tracking Map</h2>
  <iframe src="vessel_map.html"></iframe>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")

    print("DASHBOARD SUMMARY")
    print("-----------------")
    print(f"Total vessels monitored : {total_vessels}")
    print(f"Normal movements        : {normal_count}")
    print(f"Unusual movements       : {anomaly_count}")
    print(f"Average speed           : {avg_speed:.2f} knots")
    print(f"Average direction       : {avg_course:.1f} degrees")
    print(f"Max speed               : {max_speed:.2f} knots")
    print(f"\nDashboard saved to: {output_path}")
    print("Open results\\dashboard.html in your browser to view the dashboard and map.")


if __name__ == "__main__":
    main()