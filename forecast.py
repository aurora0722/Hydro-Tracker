"""
30-day groundwater level forecasting for DWLR (high-frequency) stations
using Prophet.

Only run on the ~23 DWLR stations: Prophet needs a reasonably dense,
regular time series to fit trend+seasonality, which near-daily DWLR
data provides and quarterly manual stations don't (a handful of points
a year gives Prophet nothing meaningful to learn from).

Uses only sensor-health-approved ("Normal") readings as input, same as
recharge.py and classifier.py, so a stuck/faulted sensor never gets
forecast forward as if it were real signal.
"""

import logging

import numpy as np
import pandas as pd
from prophet import Prophet

from classifier import DEPTH_THRESHOLDS

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

FORECAST_HORIZON_DAYS = 30

# ~5 months. Long enough to be a meaningful accuracy check (not just
# next-week noise), short enough that most DWLR stations still have
# substantial training history left before it, per the spec's
# "hold out the last 3-6 months" guidance.
BACKTEST_HOLDOUT_DAYS = 150

# Minimum Normal readings required to even attempt a fit. Below this,
# Prophet has nothing meaningful to learn from and we skip gracefully
# rather than return a fabricated-looking forecast.
MIN_READINGS_FOR_FORECAST = 20

# Depth boundaries (mbgl) in increasing severity, reusing the same
# thresholds classifier.py trains on, so a forecast crossing one of
# these means "would enter a worse CGWB-style category".
BOUNDARIES = [
    (DEPTH_THRESHOLDS["Safe"], "Semi-critical"),
    (DEPTH_THRESHOLDS["Semi-critical"], "Critical"),
    (DEPTH_THRESHOLDS["Critical"], "Over-exploited"),
]


def prepare_prophet_df(station_readings: pd.DataFrame) -> pd.DataFrame:
    df = station_readings.sort_values("date")[["date", "currentlevel"]].rename(
        columns={"date": "ds", "currentlevel": "y"}
    )
    return df.dropna()


def fit_and_forecast(station_readings: pd.DataFrame, horizon_days: int = FORECAST_HORIZON_DAYS) -> pd.DataFrame:
    """Fits Prophet on the station's full clean history and returns the
    next horizon_days as a DataFrame with ds, yhat, yhat_lower, yhat_upper."""
    train_df = prepare_prophet_df(station_readings)
    model = Prophet()
    model.fit(train_df)
    future = model.make_future_dataframe(periods=horizon_days, freq="D")
    forecast = model.predict(future)
    return forecast[forecast["ds"] > train_df["ds"].max()][["ds", "yhat", "yhat_lower", "yhat_upper"]].reset_index(
        drop=True
    )


def backtest_station(station_readings: pd.DataFrame, holdout_days: int = BACKTEST_HOLDOUT_DAYS) -> dict | None:
    """Trains on everything except the last holdout_days, forecasts
    forward across that holdout window, and scores against the actual
    readings that fell in it. Returns None if there isn't enough
    history on both sides of the split to make this meaningful."""
    df = prepare_prophet_df(station_readings)
    if df.empty:
        return None
    cutoff = df["ds"].max() - pd.Timedelta(days=holdout_days)
    train = df[df["ds"] <= cutoff]
    holdout = df[df["ds"] > cutoff]

    if len(train) < MIN_READINGS_FOR_FORECAST or holdout.empty:
        return None

    model = Prophet()
    model.fit(train)
    future = model.make_future_dataframe(periods=holdout_days, freq="D")
    forecast = model.predict(future)

    merged = holdout.merge(forecast[["ds", "yhat"]], on="ds", how="left").dropna()
    if merged.empty:
        return None

    errors = merged["y"] - merged["yhat"]
    mae = errors.abs().mean()
    rmse = float(np.sqrt((errors**2).mean()))
    return {"mae": round(float(mae), 3), "rmse": round(rmse, 3), "holdout_days": holdout_days, "n_holdout_readings": len(merged)}


def crossing_warning(current_level: float, forecast_df: pd.DataFrame) -> dict | None:
    """If the forecast's central estimate (yhat) crosses upward into a
    worse depth category within the horizon, returns the first such
    crossing (nearest boundary above current_level only — that's the
    narratively relevant "does it get worse" question). None if the
    station is already in the worst category or the forecast never
    crosses the next boundary up."""
    upcoming = [(b, cat) for b, cat in BOUNDARIES if current_level < b]
    if not upcoming:
        return None
    threshold_m, category_entered = upcoming[0]

    crossed = forecast_df[forecast_df["yhat"] >= threshold_m]
    if crossed.empty:
        return None
    first = crossed.iloc[0]
    return {
        "threshold_m": threshold_m,
        "category_entered": category_entered,
        "crossing_date": first["ds"].strftime("%Y-%m-%d"),
        "projected_level": round(float(first["yhat"]), 2),
    }


def summarize_trend(historical: pd.DataFrame, forecast_df: pd.DataFrame) -> str:
    last_actual = historical["currentlevel"].iloc[-1]
    last_forecast = forecast_df["yhat"].iloc[-1]
    delta = last_forecast - last_actual
    direction = "deepen (water table falling)" if delta > 0 else "rise (recharging)"
    return (
        f"Over the next {len(forecast_df)} days, the projected level is expected to {direction} "
        f"by about {abs(delta):.2f} m, from {last_actual:.2f} m to {last_forecast:.2f} m bgl."
    )


def run_forecast_for_station(station_id: str, clean_readings: pd.DataFrame) -> dict:
    """Returns a JSON-ready dict: historical series (for plotting),
    forecast, backtest accuracy, crossing warning, and a plain-language
    summary. Returns {"insufficient_data": True} if the station doesn't
    have enough Normal readings to forecast responsibly."""
    station_readings = clean_readings[clean_readings["station_id"] == station_id].sort_values("date")

    if len(station_readings) < MIN_READINGS_FOR_FORECAST:
        return {"insufficient_data": True, "n_readings": len(station_readings)}

    forecast_df = fit_and_forecast(station_readings)
    backtest = backtest_station(station_readings)
    current_level = float(station_readings["currentlevel"].iloc[-1])
    warning = crossing_warning(current_level, forecast_df)
    summary = summarize_trend(station_readings, forecast_df)

    # Trim historical series sent for plotting to the trailing year —
    # plenty of context without bloating the export for a 10-year station.
    hist_plot = station_readings[station_readings["date"] >= station_readings["date"].max() - pd.Timedelta(days=365)]

    return {
        "insufficient_data": False,
        "historical": {
            "dates": hist_plot["date"].dt.strftime("%Y-%m-%d").tolist(),
            "levels": hist_plot["currentlevel"].round(3).tolist(),
        },
        "forecast": {
            "dates": forecast_df["ds"].dt.strftime("%Y-%m-%d").tolist(),
            "yhat": forecast_df["yhat"].round(3).tolist(),
            "yhat_lower": forecast_df["yhat_lower"].round(3).tolist(),
            "yhat_upper": forecast_df["yhat_upper"].round(3).tolist(),
        },
        "backtest": backtest,
        "crossing_warning": warning,
        "summary": summary,
        "current_level": round(current_level, 2),
    }


def run_all_dwlr_forecasts(clean_readings: pd.DataFrame, stations_df: pd.DataFrame) -> dict:
    dwlr_ids = stations_df[stations_df["is_high_freq"]]["station_id"]
    return {sid: run_forecast_for_station(sid, clean_readings) for sid in dwlr_ids}


# --- State-level / national 6-month-ahead forecasts -----------------------
# Separate from the per-DWLR-station daily forecast above: this runs on
# MONTHLY mean currentlevel across all (sensor-health-approved) stations
# in a state, since the underlying manual-station readings are quarterly
# at best — daily granularity isn't meaningful at that level, but a
# monthly aggregate over many stations is dense enough for Prophet to
# find a real seasonal + trend pattern.

MONTHLY_FORECAST_HORIZON = 6
MIN_MONTHS_FOR_STATE_FORECAST = 12
NATIONAL_KEY = "India (National)"


def _monthly_series(readings: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean currentlevel, EXCLUDING months where too few
    stations reported. EMPIRICALLY, most of India's manual-station
    network reports in synchronized campaign months (thousands of
    stations at once, e.g. Jan/Aug), with only a handful of off-cycle
    stragglers in between — and those stragglers are systematically
    deeper wells (often re-checked precisely because they're already
    flagged), which swings a naive monthly mean by 10+ metres from one
    month to the next. That's a sampling artifact, not a real national
    trend, so months with well under the series' typical station count
    are dropped entirely rather than averaged in."""
    df = readings.copy()
    df["ym"] = df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby("ym").agg(y=("currentlevel", "mean"), n=("currentlevel", "size")).reset_index()
    monthly = monthly.rename(columns={"ym": "ds"})
    min_count = max(20, monthly["n"].median() * 0.3)
    monthly = monthly[monthly["n"] >= min_count]
    return monthly[["ds", "y"]].sort_values("ds").reset_index(drop=True)


def fit_and_forecast_monthly(monthly_df: pd.DataFrame, horizon_months: int = MONTHLY_FORECAST_HORIZON) -> pd.DataFrame:
    model = Prophet()
    model.fit(monthly_df)
    future = model.make_future_dataframe(periods=horizon_months, freq="MS")
    forecast = model.predict(future)
    return forecast[forecast["ds"] > monthly_df["ds"].max()][["ds", "yhat", "yhat_lower", "yhat_upper"]].reset_index(
        drop=True
    )


def _build_state_forecast_record(monthly_df: pd.DataFrame, horizon_months: int) -> dict:
    forecast_df = fit_and_forecast_monthly(monthly_df, horizon_months)
    current = float(monthly_df["y"].iloc[-1])
    as_of = monthly_df["ds"].iloc[-1].strftime("%B %Y")
    projected = float(forecast_df["yhat"].iloc[-1])
    delta = projected - current
    direction = "deepen (water table falling)" if delta > 0 else "rise (recharging)"
    summary = (
        f"As of the network's last well-sampled month ({as_of}), the average level was {current:.2f} m bgl. "
        f"Over the following {horizon_months} months, it is projected to {direction} by about "
        f"{abs(delta):.2f} m, to {projected:.2f} m bgl."
    )
    return {
        "historical": {
            "dates": monthly_df["ds"].dt.strftime("%Y-%m").tolist(),
            "levels": monthly_df["y"].round(3).tolist(),
        },
        "forecast": {
            "dates": forecast_df["ds"].dt.strftime("%Y-%m").tolist(),
            "yhat": forecast_df["yhat"].round(3).tolist(),
            "yhat_lower": forecast_df["yhat_lower"].round(3).tolist(),
            "yhat_upper": forecast_df["yhat_upper"].round(3).tolist(),
        },
        "current_level": round(current, 2),
        "summary": summary,
    }


def run_state_level_forecasts(
    clean_readings: pd.DataFrame,
    horizon_months: int = MONTHLY_FORECAST_HORIZON,
    min_months: int = MIN_MONTHS_FOR_STATE_FORECAST,
) -> dict:
    """Real 6-month-ahead Prophet forecasts for the national average and
    every state with enough monthly history — this is what powers the
    "By State" mode of the Trends & Forecasts view, replacing what used
    to be a client-side naive JS projection."""
    results = {}

    national_monthly = _monthly_series(clean_readings)
    if len(national_monthly) >= min_months:
        results[NATIONAL_KEY] = _build_state_forecast_record(national_monthly, horizon_months)

    for state, g in clean_readings.groupby("state_name"):
        monthly = _monthly_series(g)
        if len(monthly) >= min_months:
            results[state] = _build_state_forecast_record(monthly, horizon_months)

    return results


if __name__ == "__main__":
    from data_loader import load_and_prepare
    from sensor_health import get_clean_readings, run_sensor_health

    readings, stations = load_and_prepare()
    readings_status, health = run_sensor_health(readings, stations)
    clean = get_clean_readings(readings_status)

    print("=== FORECASTING ALL DWLR STATIONS ===")
    results = run_all_dwlr_forecasts(clean, stations)

    n_ok = sum(1 for r in results.values() if not r["insufficient_data"])
    n_skipped = len(results) - n_ok
    print(f"{n_ok} of {len(results)} DWLR stations forecast successfully, {n_skipped} skipped (insufficient data)")

    for sid, r in results.items():
        if r["insufficient_data"]:
            print(f"\nSKIPPED {sid}: only {r['n_readings']} Normal readings (need >= {MIN_READINGS_FOR_FORECAST})")
            continue
        print(f"\n{sid}")
        print(f"  current level: {r['current_level']} m")
        print(f"  {r['summary']}")
        if r["backtest"]:
            b = r["backtest"]
            print(f"  backtest: MAE={b['mae']}m RMSE={b['rmse']}m over {b['n_holdout_readings']} holdout readings ({b['holdout_days']}d)")
        else:
            print("  backtest: not enough history for a holdout split")
        if r["crossing_warning"]:
            w = r["crossing_warning"]
            print(f"  WARNING: projected to enter {w['category_entered']} around {w['crossing_date']} (level {w['projected_level']}m, threshold {w['threshold_m']}m)")
        else:
            print("  no threshold crossing projected in the next 30 days")

    print("\n=== 6-MONTH STATE/NATIONAL FORECASTS ===")
    state_results = run_state_level_forecasts(clean)
    print(f"{len(state_results)} of {clean['state_name'].nunique()} states (+national) forecast successfully")

    for key in [NATIONAL_KEY, "Tamil Nadu"]:
        if key in state_results:
            r = state_results[key]
            print(f"\n{key}")
            print(f"  current level: {r['current_level']} m")
            print(f"  {r['summary']}")
        else:
            print(f"\n{key}: skipped (insufficient monthly history)")
