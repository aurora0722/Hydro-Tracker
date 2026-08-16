"""
Detection speed comparison: the project's key differentiator.

For each DWLR (near-daily) station, simulates what a quarterly manual
monitoring program would have seen by downsampling that station's real
readings to ~90-day intervals, then compares how much later the
quarterly version would have detected the same critical-threshold
crossing that the real near-daily data caught immediately.

Uses only sensor-health-approved ("Normal") readings, same as every
other module, so a stuck-sensor flatline can't masquerade as "no
crossing happened" or distort the comparison.
"""

import pandas as pd

from classifier import DEPTH_THRESHOLDS

# The Semi-critical -> Critical boundary (10m bgl) is the threshold we
# simulate detecting. It's the most commonly crossed boundary in this
# dataset (see classifier.py label distribution) and the clearest
# "this now needs attention" escalation point for a monitoring program,
# vs. the rarer Critical -> Over-exploited boundary at 20m.
CRITICAL_THRESHOLD_M = DEPTH_THRESHOLDS["Semi-critical"]

QUARTERLY_BIN_DAYS = 90
MIN_READINGS_FOR_COMPARISON = 10


def resample_quarterly(station_readings: pd.DataFrame, bin_days: int = QUARTERLY_BIN_DAYS) -> pd.DataFrame:
    """Downsamples a station's readings to simulate quarterly manual
    monitoring: keep only the first reading within each ~90-day window,
    binned from that station's own first reading date."""
    df = station_readings.sort_values("date").reset_index(drop=True)
    start = df["date"].iloc[0]
    bin_index = (df["date"] - start).dt.days // bin_days
    resampled = df.groupby(bin_index).first().reset_index(drop=True)
    return resampled


def find_first_crossing(readings: pd.DataFrame, threshold_m: float) -> pd.Timestamp | None:
    """First date currentlevel transitions from below threshold_m to at
    or above it. None if the series never does (e.g. always been above,
    or never reached it)."""
    df = readings.sort_values("date").reset_index(drop=True)
    prev = df["currentlevel"].shift(1)
    crossed = (prev < threshold_m) & (df["currentlevel"] >= threshold_m)
    if not crossed.any():
        return None
    return df.loc[crossed.idxmax(), "date"]


def compare_detection_speed(
    station_id: str, clean_readings: pd.DataFrame, threshold_m: float = CRITICAL_THRESHOLD_M
) -> dict | None:
    station_readings = clean_readings[clean_readings["station_id"] == station_id].sort_values("date").reset_index(
        drop=True
    )
    if len(station_readings) < MIN_READINGS_FOR_COMPARISON:
        return None

    real_crossing_date = find_first_crossing(station_readings, threshold_m)
    if real_crossing_date is None:
        return None

    quarterly = resample_quarterly(station_readings)

    # First quarterly-visible reading on/after the real crossing that
    # itself already shows the threshold breached — i.e. how long a
    # quarterly-cadence program would have taken to also catch it,
    # counting from the moment it actually happened.
    after = quarterly[(quarterly["date"] >= real_crossing_date) & (quarterly["currentlevel"] >= threshold_m)]
    if after.empty:
        # Quarterly sampling would have missed this crossing entirely
        # within the available history — still worth surfacing, but
        # without a finite delay_days number.
        quarterly_detection_date = None
        delay_days = None
        missed_entirely = True
    else:
        quarterly_detection_date = after.iloc[0]["date"]
        delay_days = (quarterly_detection_date - real_crossing_date).days
        missed_entirely = False

    return {
        "station_id": station_id,
        "threshold_m": threshold_m,
        "real_crossing_date": real_crossing_date,
        "quarterly_crossing_date": quarterly_detection_date,
        "delay_days": delay_days,
        "missed_entirely": missed_entirely,
        "real_series": station_readings,
        "quarterly_series": quarterly,
    }


def _series_payload(df: pd.DataFrame) -> dict:
    return {"dates": df["date"].dt.strftime("%Y-%m-%d").tolist(), "levels": df["currentlevel"].round(3).tolist()}


def run_detection_speed_comparison(
    clean_readings: pd.DataFrame, stations_df: pd.DataFrame, threshold_m: float = CRITICAL_THRESHOLD_M
) -> list[dict]:
    dwlr_ids = stations_df[stations_df["is_high_freq"]]["station_id"]
    meta = stations_df.set_index("station_id")

    results = []
    for sid in dwlr_ids:
        comparison = compare_detection_speed(sid, clean_readings, threshold_m)
        if comparison is None or comparison["missed_entirely"]:
            continue
        row = meta.loc[sid]
        summary = (
            f"Quarterly monitoring would have detected this critical drop "
            f"{comparison['delay_days']} days later than DWLR real-time monitoring "
            f"(real-time: {comparison['real_crossing_date'].date()}, quarterly-equivalent: "
            f"{comparison['quarterly_crossing_date'].date()})."
        )
        results.append(
            {
                "station_id": sid,
                "station_name": row["station_name"],
                "district_name": row["district_name"],
                "state_name": row["state_name"],
                "threshold_m": threshold_m,
                "real_crossing_date": comparison["real_crossing_date"].strftime("%Y-%m-%d"),
                "quarterly_crossing_date": comparison["quarterly_crossing_date"].strftime("%Y-%m-%d"),
                "delay_days": comparison["delay_days"],
                "summary": summary,
                "real_series": _series_payload(comparison["real_series"]),
                "quarterly_series": _series_payload(comparison["quarterly_series"]),
            }
        )

    results.sort(key=lambda r: r["delay_days"], reverse=True)
    return results


def select_alert_example(comparison_results: list[dict]) -> dict | None:
    """Picks the single most illustrative detection-speed event (largest
    delay) and formats it as a mock SMS/WhatsApp alert that would have
    fired historically."""
    if not comparison_results:
        return None
    best = comparison_results[0]
    sms_text = (
        f"[HydroTrack Alert] {best['station_name']} ({best['district_name']}, {best['state_name']}) "
        f"crossed the Critical groundwater threshold ({best['threshold_m']:.0f}m bgl) on {best['real_crossing_date']}. "
        f"Immediate attention recommended."
    )
    whatsapp_text = (
        f"⚠️ *Groundwater Alert*\n{best['station_name']}, {best['district_name']} district has crossed into "
        f"*Critical* status (>{best['threshold_m']:.0f}m below ground level) as of {best['real_crossing_date']}.\n\n"
        f"A quarterly manual check would not have caught this until {best['quarterly_crossing_date']} — "
        f"{best['delay_days']} days later."
    )
    return {
        "station_id": best["station_id"],
        "station_name": best["station_name"],
        "district_name": best["district_name"],
        "state_name": best["state_name"],
        "crossing_date": best["real_crossing_date"],
        "quarterly_crossing_date": best["quarterly_crossing_date"],
        "delay_days": best["delay_days"],
        "threshold_m": best["threshold_m"],
        "sms_text": sms_text,
        "whatsapp_text": whatsapp_text,
    }


if __name__ == "__main__":
    from data_loader import load_and_prepare
    from sensor_health import get_clean_readings, run_sensor_health

    readings, stations = load_and_prepare()
    readings_status, health = run_sensor_health(readings, stations)
    clean = get_clean_readings(readings_status)

    print(f"=== DETECTION SPEED COMPARISON (threshold={CRITICAL_THRESHOLD_M}m bgl) ===")
    results = run_detection_speed_comparison(clean, stations)
    print(f"{len(results)} of 23 DWLR stations have a usable real critical-threshold crossing")

    for r in results:
        print(f"\n{r['station_name']} ({r['district_name']}, {r['state_name']})")
        print(f"  {r['summary']}")

    print("\n=== FEATURED ALERT EXAMPLE ===")
    alert = select_alert_example(results)
    if alert:
        print("SMS:")
        print(" ", alert["sms_text"])
        print("WhatsApp:")
        print(" ", alert["whatsapp_text"].encode("ascii", "replace").decode())
    else:
        print("No usable detection-speed example found.")
