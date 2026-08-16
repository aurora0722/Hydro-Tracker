"""
Groundwater recharge estimation using the Water Table Fluctuation (WTF)
method.

WTF FORMULA (the standard CGWB approach, explain this to judges):
    Recharge = Specific Yield (Sy) x Rise in water table (delta-h)

Intuition: when the water table rises by delta-h metres, that rise
didn't happen for free — it took Sy x delta-h cubic metres of water per
square metre of aquifer to fill the pore space and push the water table
up by that much (Sy is the fraction of aquifer volume that actually
drains/fills, since soil/rock isn't 100% open pore space). So a rise in
the water table is used as a proxy for how much water infiltrated and
recharged the aquifer.

This is only valid on the RISING limb of the hydrograph — declines
(water table getting deeper) represent discharge (pumping, drainage,
evapotranspiration), not negative recharge, so they contribute 0 here,
not a negative number.

Because `currentlevel` is depth-to-water (mbgl), a *decrease* in
currentlevel between two readings means the water table rose:
    rise_m = max(0, previous_currentlevel - current_currentlevel)

Only "Normal" (sensor_health-approved) readings are used, so a stuck or
glitched sensor never gets counted as a multi-metre "recharge event".
"""

import numpy as np
import pandas as pd

# Default specific yield: ~0.08 is a typical literature value for
# alluvial (sandy/gravelly) aquifers, which cover a large share of the
# Indo-Gangetic plain. This is the fallback for any state not listed
# below, and is fully overridable per station/region from the UI.
DEFAULT_SPECIFIC_YIELD = 0.08

# Illustrative per-state defaults based on each state's dominant aquifer
# type (literature-typical Sy ranges, midpoint used):
#   Alluvial (sand/gravel, high porosity):        Sy ~ 0.10-0.15
#   Desert/aeolian alluvium (Rajasthan):           Sy ~ 0.05-0.10
#   Laterite/coastal sediments (Kerala):           Sy ~ 0.04-0.06
#   Basalt / Deccan trap (weathered, fractured):   Sy ~ 0.02-0.03
#   Hard rock — granite/gneiss (peninsular India): Sy ~ 0.015-0.025
# NOTE: these are demonstration defaults, not calibrated aquifer-test
# values. A production deployment would pull Sy from CGWB's official
# aquifer maps per station. Override via the `overrides` dict below —
# the Streamlit UI exposes this as a per-station/region slider.
REGIONAL_SPECIFIC_YIELD = {
    "Punjab": 0.12, "Haryana": 0.12, "Uttar Pradesh": 0.12, "Bihar": 0.12,
    "West Bengal": 0.10, "Assam": 0.10,
    "Rajasthan": 0.07,
    "Kerala": 0.05,
    "Gujarat": 0.03, "Maharashtra": 0.025, "Madhya Pradesh": 0.025, "Chhattisgarh": 0.025,
    "Tamil Nadu": 0.02, "Karnataka": 0.02, "Andhra Pradesh": 0.02, "Telangana": 0.02,
    "Jharkhand": 0.02, "Odisha": 0.03,
}


def get_specific_yield(state_name: str, overrides: dict | None = None) -> float:
    if overrides and state_name in overrides:
        return overrides[state_name]
    return REGIONAL_SPECIFIC_YIELD.get(state_name, DEFAULT_SPECIFIC_YIELD)


def compute_recharge_events(clean_readings: pd.DataFrame, specific_yield_overrides: dict | None = None) -> pd.DataFrame:
    """One row per consecutive pair of Normal readings at a station, with
    the rise (if any) and the WTF recharge estimate for that interval."""
    df = clean_readings.sort_values(["station_id", "date"]).reset_index(drop=True).copy()

    grp = df.groupby("station_id")
    df["prev_level"] = grp["currentlevel"].shift(1)
    df["prev_date"] = grp["date"].shift(1)
    df["days_elapsed"] = (df["date"] - df["prev_date"]).dt.days

    df["rise_m"] = (df["prev_level"] - df["currentlevel"]).clip(lower=0)
    df["specific_yield"] = df["state_name"].map(lambda s: get_specific_yield(s, specific_yield_overrides))

    # recharge_m: depth-equivalent volume of water recharged per unit
    # area over this interval (metres of water column per m^2), the
    # standard WTF output unit.
    df["recharge_m"] = df["specific_yield"] * df["rise_m"]
    df["recharge_rate_m_per_day"] = df["recharge_m"] / df["days_elapsed"].replace(0, np.nan)

    return df.dropna(subset=["days_elapsed"])


def aggregate_annual_recharge(events: pd.DataFrame) -> pd.DataFrame:
    """Sum recharge across all rising intervals within each calendar
    year, per station. Summing (rather than just peak-to-trough) is the
    standard WTF refinement for capturing multiple recharge episodes
    (e.g. successive monsoon rain events) within one year."""
    df = events.copy()
    df["year"] = df["date"].dt.year
    agg = (
        df.groupby(["station_id", "year"])
        .agg(total_recharge_m=("recharge_m", "sum"), n_rise_events=("rise_m", lambda s: (s > 0).sum()))
        .reset_index()
    )
    return agg


def recent_recharge_summary(events: pd.DataFrame, window_days: int = 90) -> pd.DataFrame:
    """Per-station trailing-window recharge total, for map popups / the
    analyst dashboard — 'how much recharge has this station seen
    recently'."""

    def _summary(g: pd.DataFrame) -> pd.Series:
        cutoff = g["date"].max() - pd.Timedelta(days=window_days)
        recent = g[g["date"] >= cutoff]
        return pd.Series(
            {
                "recent_recharge_m": recent["recharge_m"].sum(),
                "recent_window_days": window_days,
                "specific_yield_used": g["specific_yield"].iloc[-1],
            }
        )

    return events.groupby("station_id").apply(_summary, include_groups=False).reset_index()


def run_recharge_estimation(
    readings_with_status: pd.DataFrame, specific_yield_overrides: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Full pipeline entry point. Expects readings that already carry a
    `reading_status` column from sensor_health.run_sensor_health.
    Returns (events, annual_recharge, recent_summary)."""
    clean = readings_with_status[readings_with_status["reading_status"] == "Normal"]
    events = compute_recharge_events(clean, specific_yield_overrides)
    annual = aggregate_annual_recharge(events)
    recent = recent_recharge_summary(events)
    return events, annual, recent


if __name__ == "__main__":
    from data_loader import load_and_prepare
    from sensor_health import run_sensor_health

    readings, stations = load_and_prepare()
    readings_status, health = run_sensor_health(readings, stations)

    events, annual, recent = run_recharge_estimation(readings_status)

    print("=== RECHARGE EVENTS (sample) ===")
    print(f"{len(events):,} intervals computed from {(readings_status['reading_status']=='Normal').sum():,} Normal readings")
    print(f"Rise (recharge) events: {(events['rise_m']>0).sum():,} ({(events['rise_m']>0).mean()*100:.1f}%)")

    print("\n=== SPECIFIC YIELD USED (by state, sample) ===")
    for s in ["Tamil Nadu", "Rajasthan", "Punjab", "Kerala", "Odisha (default demo)"]:
        print(f"  {s}: Sy = {get_specific_yield(s.split(' (')[0])}")

    print("\n=== ANNUAL RECHARGE - example DWLR station (Maruthur2) ===")
    mid = "Maruthur2 | Cuddalore | Tamil Nadu"
    print(annual[annual["station_id"] == mid].to_string(index=False))

    print("\n=== ANNUAL RECHARGE - example DWLR station (RAMGARH1, Rajasthan) ===")
    mid2 = "RAMGARH1 | Alwar | Rajasthan"
    print(annual[annual["station_id"] == mid2].to_string(index=False))

    print("\n=== RECENT (90-day) RECHARGE - all DWLR stations ===")
    hf_ids = stations[stations["is_high_freq"]]["station_id"]
    recent_hf = recent[recent["station_id"].isin(hf_ids)].merge(
        stations[["station_id", "station_name", "state_name"]], on="station_id"
    )
    print(recent_hf[["station_name", "state_name", "recent_recharge_m", "specific_yield_used"]]
          .sort_values("recent_recharge_m", ascending=False).to_string(index=False))

    print("\n=== SANITY CHECK: recharge_m should be 0 wherever rise_m is 0 ===")
    bad = events[(events["rise_m"] == 0) & (events["recharge_m"] != 0)]
    print(f"violations: {len(bad)}")
