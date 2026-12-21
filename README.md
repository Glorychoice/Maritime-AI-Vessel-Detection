Project Overview: AI-Based Maritime Vessel Behaviour Detection and Geospatial Monitoring System

Introduction
Maritime vessels continuously transmit Automatic Identification System (AIS) data containing their identity (MMSI), position (latitude and longitude), speed, direction (course), and timestamp. While this data is valuable for monitoring sea traffic, raw AIS datasets are large, noisy, and difficult to inspect manually. This project builds an end-to-end Python system that processes AIS tracking data, detects potentially unusual vessel movements using machine learning, evaluates the model, and displays the results on an interactive geospatial map and dashboard.

Problem Statement
Manual inspection of thousands of vessel records is slow and impractical. Raw AIS data does not tell an analyst which movements are normal and which are unusual. The system needs to automatically identify patterns such as a ship suddenly changing direction, a vessel travelling unusually fast or slowly, a vessel remaining in one location for too long (loitering), or a vessel drifting slowly or moving outside expected traffic patterns.

Main Goal and Objectives
The main goal is to develop a Python-based maritime monitoring system that cleans and processes AIS vessel data using Pandas and Polars, performs SQL-based analysis using DuckDB, engineers movement features (distance travelled, time difference, speed change, course change, and implied speed), trains an Isolation Forest anomaly detection model using Scikit-learn, evaluates performance using Accuracy, Precision, Recall, F1-score, and anomaly scores, creates evaluation charts with Matplotlib and an interactive vessel map with Folium, and presents all metrics in an HTML monitoring dashboard.

Tools and Technologies
Python 3.11 (main programming language), Pandas and Polars (data cleaning, feature engineering, and fast processing), DuckDB (SQL queries and analytical summaries), Scikit-learn (Isolation Forest anomaly detection and evaluation metrics), Matplotlib (evaluation report charts), Folium (interactive geospatial vessel tracking map), and VS Code with Git and GitHub (development, version control, and portfolio publication).

Workflow and Methodology
First, a reproducible AIS benchmark dataset was generated at data/raw/ais_data.csv with 2,000 records across 25 vessels, including injected anomalies for evaluation. Second, data processing cleaned duplicates, validated coordinates and speeds, sorted by vessel and time, and engineered movement features including Distance_km, Time_Diff_Min, Speed_Change, Course_Change, and Implied_Speed_Knots. Third, SQL analysis loaded processed data into DuckDB at data/maritime.duckdb to summarize vessel counts, fastest observations, sharp turns, and rule-based anomaly events. Fourth, an Isolation Forest model with contamination set to 0.02 was trained on scaled movement features. Fifth, evaluation compared predicted anomalies against benchmark labels and generated results/evaluation_report.png. Finally, visualisation and dashboard scripts built results/vessel_map.html showing vessel routes with normal points in blue and flagged anomalies in red, alongside results/dashboard.html.

Key Results
Total AIS records processed: 2,000. Vessels monitored: 25. Normal vessel movements: 1,960. Unusual movements detected: 40 (2.00%). Average speed: 10.80 knots. Maximum speed: 41.86 knots. Model evaluation: Accuracy 97.55%, Precision 30.00%, Recall 36.36%, F1-score 32.88%. Confusion matrix: True Negatives 1,939, False Positives 28, False Negatives 21, True Positives 12.

Limitations and Ethical Note
Isolation Forest produces relative anomaly scores, not calibrated probabilities, so anomaly scores should not be presented as confidence percentages without additional calibration. The system identifies potentially unusual behaviour only and does not prove illegal or dangerous activity. Results depend on data quality and threshold selection, so human review remains important.

Summary
This project demonstrates a complete, reproducible Python data science and geospatial workflow from raw AIS data cleaning and SQL analytics to unsupervised machine learning, honest model evaluation, and interactive mapping. It is published on GitHub as a portfolio project showcasing Python, Polars, DuckDB, Scikit-learn, Matplotlib, and Folium skills.

## Actual Results

- Total AIS records processed: 2,000
- Total vessels monitored: 25
- Normal vessel movements: 1,960
- Unusual movements flagged: 40 (2.00%)
- Benchmark anomalies injected: 33
- Model evaluation:
  - Accuracy: 97.55%
  - Precision: 30.00%
  - Recall: 36.36%
  - F1-score: 32.88%
- Outputs:
  - Dashboard: `results/dashboard.html`
  - Interactive map: `results/vessel_map.html`
  - Evaluation chart: `results/evaluation_report.png`
  - SQL report: `results/sql_analysis.txt`