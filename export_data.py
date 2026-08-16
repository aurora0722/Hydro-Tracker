"""
Runs the full analysis pipeline (data_loader -> sensor_health -> recharge/
classifier -> forecast -> detection_speed) once, and writes the results
into dashboard_template.html's embedded JSON <script> blocks, producing
the final dashboard.html deliverable.

This is the ONLY place that touches dashboard_template.html's data. The
JS/HTML/CSS logic lives in the template and should never need to change
just because the underlying numbers changed — re-run this script and
the page picks up new results automatically.
"""

import json

import numpy as np
import pandas as pd

from classifier import FEATURE_COLUMNS, assign_labels, build_features, fit_production_model, predict_latest_status
from data_loader import load_and_prepare
from detection_speed import run_detection_speed_comparison, select_alert_example
from forecast import run_all_dwlr_forecasts, run_state_level_forecasts
from sensor_health import get_clean_readings, run_sensor_health

TEMPLATE_PATH = "dashboard_template.html"
OUTPUT_PATH = "dashboard.html"

GW_STATUS_SLUG = {
    "Safe": "safe",
    "Semi-critical": "semicritical",
    "Critical": "critical",
    "Over-exploited": "overexploited",
}
HEALTH_STATUS_SLUG = {
    "Normal": "normal",
    "Anomaly Detected": "anomaly",
    "Possible Sensor Fault": "fault",
    "Offline": "offline",
}

# Short display codes (state abbreviation + sequential number), since
# the internal station_id (name|district|state composite key) is too
# long to show as a "station code" in tables/popups. These aren't
# official CGWB codes — just a stable, readable identifier generated
# from the data.
STATE_CODES = {
    "Andaman And Nicobar Islands": "AN",
    "Andhra Pradesh": "AP",
    "Arunachal Pradesh": "AR",
    "Assam": "AS",
    "Bihar": "BR",
    "Chandigarh": "CH",
    "Chhattisgarh": "CG",
    "Delhi": "DL",
    "Goa": "GA",
    "Gujarat": "GJ",
    "Haryana": "HR",
    "Himachal Pradesh": "HP",
    "Jammu And Kashmir": "JK",
    "Jharkhand": "JH",
    "Karnataka": "KA",
    "Kerala": "KL",
    "Madhya Pradesh": "MP",
    "Maharashtra": "MH",
    "Manipur": "MN",
    "Meghalaya": "ML",
    "Nagaland": "NL",
    "Odisha": "OD",
    "Puducherry": "PY",
    "Punjab": "PB",
    "Rajasthan": "RJ",
    "Tamil Nadu": "TN",
    "Telangana": "TS",
    "The Dadra And Nagar Haveli And Daman And Diu": "DN",
    "Tripura": "TR",
    "Uttar Pradesh": "UP",
    "Uttarakhand": "UK",
    "West Bengal": "WB",
}


def assign_short_codes(master: pd.DataFrame) -> pd.Series:
    """One short code per station_id, stable across re-runs (sorted by
    station_id before numbering, not by any volatile ordering)."""
    codes = pd.Series(index=master["station_id"], dtype=object)
    ordered = master.sort_values("station_id")
    counters = {}
    for state, station_id in zip(ordered["state_name"], ordered["station_id"]):
        prefix = STATE_CODES.get(state, "XX")
        counters[prefix] = counters.get(prefix, 0) + 1
        codes[station_id] = f"{prefix}-{counters[prefix]:04d}"
    return codes.reindex(master["station_id"]).values


def build_station_master(stations: pd.DataFrame, health: pd.DataFrame, latest: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """One row per station with everything the dashboard needs. Level/
    trend/date prefer the classifier's latest-Normal-reading snapshot,
    but always fall back to that station's actual last raw reading (so
    the map/table never has to render a missing level) — only the
    gw_status itself becomes "unknown" when classification wasn't
    possible (e.g. a station with only 1 ever reading)."""
    df = stations.merge(health[["station_id", "health_status"]], on="station_id", how="left")
    df = df.merge(
        latest[["station_id", "currentlevel", "trend_m_per_year", "date", "predicted_status"]],
        on="station_id",
        how="left",
        suffixes=("", "_latest"),
    )

    last_raw = (
        readings.sort_values("date")
        .groupby("station_id")
        .tail(1)
        .set_index("station_id")[["currentlevel", "date"]]
        .rename(columns={"currentlevel": "raw_level", "date": "raw_date"})
    )
    df = df.merge(last_raw, on="station_id", how="left")

    df["level"] = df["currentlevel"].fillna(df["raw_level"])
    df["date"] = df["date"].fillna(df["raw_date"])
    df["trend_m_per_year"] = df["trend_m_per_year"].fillna(0.0)
    df["health_status"] = df["health_status"].fillna("Normal")
    return df


def to_station_rows(master: pd.DataFrame) -> list:
    rows = []
    for _, r in master.iterrows():
        gw_status = GW_STATUS_SLUG.get(r["predicted_status"], "unknown")
        health_status = HEALTH_STATUS_SLUG.get(r["health_status"], "normal")
        rows.append(
            [
                r["station_id"],
                r["station_name"],
                r["district_name"],
                r["state_name"],
                round(float(r["latitude"]), 5),
                round(float(r["longitude"]), 5),
                round(float(r["level"]), 3),
                round(float(r["trend_m_per_year"]), 3),
                r["date"].strftime("%Y-%m-%d") if pd.notna(r["date"]) else "",
                gw_status,
                r["basin"] if pd.notna(r["basin"]) else "",
                "dwlr" if r["is_high_freq"] else "manual",
                health_status,
                r["short_code"],
            ]
        )
    return rows


def build_station_history(clean_readings: pd.DataFrame) -> dict:
    """Every sensor-health-approved reading, per station — powers the
    Live Graph / Historical Data actions for ANY station (not just the
    22 DWLR ones the Prophet forecasts cover). Real data throughout:
    dense for DWLR stations, sparse (quarterly, a couple dozen points)
    for manual ones — shown as such, not padded or faked."""
    history = {}
    for station_id, g in clean_readings.groupby("station_id"):
        g = g.sort_values("date")
        history[station_id] = {
            "dates": g["date"].dt.strftime("%Y-%m-%d").tolist(),
            "levels": g["currentlevel"].round(3).tolist(),
        }
    return history


def build_series(clean_readings: pd.DataFrame) -> tuple[dict, dict]:
    """Monthly mean currentlevel, nationally and per-state, computed
    from sensor-health-approved readings only (so a stuck DWLR sensor
    can't drag a monthly average off toward its flatlined value)."""
    df = clean_readings.copy()
    df["ym"] = df["date"].dt.to_period("M").astype(str)

    national = df.groupby("ym")["currentlevel"].mean().sort_index()
    national_series = {"m": national.index.tolist(), "l": [round(float(v), 3) for v in national.tolist()]}

    state_series = {}
    for state, g in df.groupby("state_name"):
        s = g.groupby("ym")["currentlevel"].mean().sort_index()
        if len(s) < 2:
            continue
        state_series[state] = {"m": s.index.tolist(), "l": [round(float(v), 3) for v in s.tolist()]}

    return state_series, national_series


def inject_json_blocks(template_text: str, blocks: dict) -> str:
    """Replaces (or, if not present yet, inserts) each
    <script id="X" type="application/json">...</script> block. Escaping
    "</" -> "<\\/" is a standard precaution so no embedded string value
    can accidentally close the <script> tag early."""
    lines = template_text.splitlines(keepends=True)
    out = []
    inserted_ids = set()

    for line in lines:
        matched_id = None
        for block_id in blocks:
            if f'id="{block_id}"' in line and 'type="application/json"' in line:
                matched_id = block_id
                break
        if matched_id:
            payload = json.dumps(blocks[matched_id], separators=(",", ":")).replace("</", "<\\/")
            out.append(f'  <script id="{matched_id}" type="application/json">{payload}</script>\n')
            inserted_ids.add(matched_id)
        else:
            out.append(line)

    missing = [bid for bid in blocks if bid not in inserted_ids]
    if missing:
        anchor = 'id="national-series-data"'
        for i, line in enumerate(out):
            if anchor in line:
                new_lines = []
                for bid in missing:
                    payload = json.dumps(blocks[bid], separators=(",", ":")).replace("</", "<\\/")
                    new_lines.append(f'  <script id="{bid}" type="application/json">{payload}</script>\n')
                out = out[: i + 1] + new_lines + out[i + 1 :]
                break

    return "".join(out)


def run_export() -> None:
    print("Loading and cleaning data...")
    readings, stations = load_and_prepare()

    print("Running sensor health checks...")
    readings_status, health = run_sensor_health(readings, stations)
    clean = get_clean_readings(readings_status)

    print("Building classifier features and training production model...")
    features = build_features(clean)
    labeled = assign_labels(features)
    model = fit_production_model(labeled, FEATURE_COLUMNS)
    latest = predict_latest_status(labeled, model, FEATURE_COLUMNS)

    print("Forecasting all DWLR stations (Prophet)...")
    dwlr_forecasts = run_all_dwlr_forecasts(clean, stations)

    print("Forecasting 6-month state/national levels (Prophet)...")
    state_forecasts = run_state_level_forecasts(clean)

    print("Computing detection-speed comparison...")
    detection_speed = run_detection_speed_comparison(clean, stations)
    alert_example = select_alert_example(detection_speed)

    print("Building station master table...")
    master = build_station_master(stations, health, latest, readings)
    master["short_code"] = assign_short_codes(master)
    station_rows = to_station_rows(master)
    state_series, national_series = build_series(clean)

    print("Building per-station history (Live Graph / Historical Data)...")
    station_history = build_station_history(clean)

    blocks = {
        "station-data": station_rows,
        "state-series-data": state_series,
        "national-series-data": national_series,
        "dwlr-forecast-data": dwlr_forecasts,
        "detection-speed-data": detection_speed,
        "alert-example-data": alert_example,
        "state-forecast-data": state_forecasts,
        "station-history-data": station_history,
    }

    print(f"Reading template: {TEMPLATE_PATH}")
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        template_text = f.read()

    print("Injecting real data into template...")
    output_text = inject_json_blocks(template_text, blocks)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(f"\nWrote {OUTPUT_PATH} ({len(output_text)/1e6:.1f} MB)")
    print(f"  stations: {len(station_rows):,}")
    gw_counts = master["predicted_status"].value_counts(dropna=False)
    print(f"  gw_status breakdown: {dict(gw_counts)}")
    print(f"  DWLR forecasts: {sum(1 for f in dwlr_forecasts.values() if not f['insufficient_data'])} of {len(dwlr_forecasts)}")
    print(f"  state/national 6-month forecasts: {len(state_forecasts)}")
    print(f"  detection-speed examples: {len(detection_speed)}")
    print(f"  featured alert: {'yes' if alert_example else 'none'}")


if __name__ == "__main__":
    run_export()
