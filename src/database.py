"""
DuckDB SQL analysis for processed AIS vessel data.
Creates a local DuckDB database and runs analytical queries.
Output: data/maritime.duckdb and results/sql_analysis.txt
"""

from pathlib import Path
import duckdb

def main():
    processed_csv = Path("data/processed/ais_processed.csv")
    db_path = Path("data/maritime.duckdb")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    output_txt = results_dir / "sql_analysis.txt"

    if not processed_csv.exists():
        raise FileNotFoundError(f"Missing processed data: {processed_csv}. Run data_processing.py first.")

    # Connect to local DuckDB database
    con = duckdb.connect(str(db_path))
    print(f"Connected to DuckDB database: {db_path}")

    # Load processed CSV into a table
    con.execute(f"""
        CREATE OR REPLACE TABLE vessel_activity AS
        SELECT * FROM read_csv_auto('{processed_csv.as_posix()}', header=True);
    """)

    # 1. Overall summary
    q1 = con.execute("""
        SELECT
            COUNT(*) AS total_records,
            COUNT(DISTINCT MMSI) AS unique_vessels,
            ROUND(AVG(Speed), 2) AS avg_speed_knots,
            ROUND(MAX(Speed), 2) AS max_speed_knots,
            ROUND(AVG(Course_Change), 2) AS avg_course_change_deg,
            ROUND(MAX(Distance_km), 3) AS max_distance_km
        FROM vessel_activity;
    """).fetchdf()

    # 2. Top 5 fastest vessel observations
    q2 = con.execute("""
        SELECT MMSI, Timestamp, Latitude, Longitude, Speed, Course, Course_Change
        FROM vessel_activity
        ORDER BY Speed DESC
        LIMIT 5;
    """).fetchdf()

    # 3. Vessels with the largest average course change (sharp turning behaviour)
    q3 = con.execute("""
        SELECT
            MMSI,
            COUNT(*) AS observations,
            ROUND(AVG(Speed), 2) AS avg_speed,
            ROUND(AVG(Course_Change), 2) AS avg_course_change,
            ROUND(MAX(Course_Change), 2) AS max_course_change
        FROM vessel_activity
        GROUP BY MMSI
        ORDER BY avg_course_change DESC
        LIMIT 5;
    """).fetchdf()

    # 4. Count of candidate abnormal movement events (rule-based pre-check)
    q4 = con.execute("""
        SELECT
            SUM(CASE WHEN Speed > 25 THEN 1 ELSE 0 END) AS high_speed_events,
            SUM(CASE WHEN Speed < 1 THEN 1 ELSE 0 END) AS loitering_or_stationary_events,
            SUM(CASE WHEN Course_Change > 90 THEN 1 ELSE 0 END) AS sharp_turn_events,
            SUM(CASE WHEN Distance_km > 4 THEN 1 ELSE 0 END) AS large_step_events
        FROM vessel_activity;
    """).fetchdf()

    # Save summary text for GitHub portfolio
    lines = []
    lines.append("MARITIME AIS DUCKDB SQL ANALYSIS")
    lines.append("=" * 40)
    lines.append("\n1. Overall Dataset Summary:")
    lines.append(q1.to_string(index=False))
    lines.append("\n2. Top 5 Fastest Vessel Observations:")
    lines.append(q2.to_string(index=False))
    lines.append("\n3. Top 5 Vessels by Average Course Change:")
    lines.append(q3.to_string(index=False))
    lines.append("\n4. Candidate Abnormal Movement Counts (Rule-based):")
    lines.append(q4.to_string(index=False))

    report_text = "\n".join(lines)
    output_txt.write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"\nSQL analysis report saved to: {output_txt}")

    con.close()


if __name__ == "__main__":
    main()