# HydroTrack — Real-time Groundwater Resource Evaluation using DWLR Data

SIH prototype for CGWB / Ministry of Jal Shakti, built on a real CGWB "changes in depth to water level" dataset (550,850 readings, 2013–2023, 23,979 stations across 32 states, of which 23 are true near-daily DWLR high-frequency stations and the rest are quarterly/periodic manual stations).

**[Open dashboard.html](./dashboard.html)** — self-contained, real data embedded, no server required.

## What it does

- **Sensor health monitoring** — detects flatlined/stuck readings, 3-sigma jumps, and reporting gaps per station, so bad sensor data never corrupts downstream analysis (`sensor_health.py`).
- **Recharge estimation** — Water Table Fluctuation method (recharge = specific yield × rise in water level), with per-state specific yield defaults (`recharge.py`).
- **ML groundwater classification** — a trained RandomForestClassifier assigns Safe / Semi-critical / Critical / Over-exploited status from level + trend + recharge + season, validated against a noise-robustness stress test (`classifier.py`).
- **Detection speed comparison** — the key differentiator: for each DWLR station, compares how much sooner near-daily monitoring catches a critical-threshold crossing than a simulated quarterly manual check (`detection_speed.py`).
- **Forecasting** — real Prophet-based 30-day forecasts per DWLR station (with backtested MAE/RMSE) and 6-month state/national forecasts (`forecast.py`).
- **Interactive dashboard** — India map with DWLR/manual distinction, Citizen/Farmer vs Analyst/Official views, historical alert simulation, Reports charts, 12-language switcher.

## Structure

```
data_loader.py       load + clean the raw CGWB export, classify DWLR vs manual stations
sensor_health.py     flatline/anomaly/gap detection, per-station health status
recharge.py          Water Table Fluctuation recharge estimation
classifier.py        RandomForest groundwater status classifier
forecast.py          Prophet forecasting (per-DWLR-station and per-state/national)
detection_speed.py   DWLR vs quarterly-monitoring detection-speed comparison
export_data.py        runs the full pipeline and writes dashboard.html
dashboard_template.html   the dashboard's HTML/CSS/JS shell (edit this, not dashboard.html)
dashboard.html        generated deliverable — do not edit directly, re-run export_data.py instead
```

## Running it

Requires `pandas`, `numpy`, `scikit-learn`, `prophet`, and the raw CGWB export CSV (`cgwb-changes-in-depth-to-water-level (1).csv`, not included in this repo) placed in the project root.

```bash
python export_data.py
```

This regenerates `dashboard.html` with fresh data. Open it directly in a browser — no server needed.

## Notes

- Data is a fixed historical export through March 2023, captioned as such throughout the dashboard — not a live feed.
- `cgwb_clean.csv` is a cached, cleaned copy of the raw dataset (deduplicated, station-classified); regenerate it with `data_loader.load_and_prepare(force_reload=True)` if the raw source changes.
