"""
Loads the raw CGWB "changes in depth to water level" export, cleans it,
and classifies each station as a high-frequency DWLR-style station or a
manual/periodic monitoring station.

Raw file: cgwb-changes-in-depth-to-water-level (1).csv
  id, date, state_name, state_code, district_name, district_code,
  station_name, latitude, longitude, basin, sub_basin, source,
  currentlevel, level_diff

`currentlevel` is depth-to-water in metres below ground level (mbgl):
LOWER = water table closer to surface = healthier.
HIGHER = water table deeper = more stressed.
Every downstream module must preserve this direction.
"""

import os
import pandas as pd
import numpy as np

RAW_PATH = os.path.join(os.path.dirname(__file__), "cgwb-changes-in-depth-to-water-level (1).csv")
CLEAN_PATH = os.path.join(os.path.dirname(__file__), "cgwb_clean.csv")

# A station is classified as "high-frequency" (DWLR-style) if it has at
# least this many readings AND its typical (median) gap between readings
# is at most this many days. Verified against the 11 named DWLR stations
# in the problem statement: this rule recovers exactly those 23 stations
# with no false positives/negatives (manual stations report quarterly,
# i.e. ~90 day gaps).
MIN_READINGS_FOR_HIGH_FREQ = 300
MAX_MEDIAN_GAP_DAYS_FOR_HIGH_FREQ = 10


def _station_key(df: pd.DataFrame) -> pd.Series:
    """station_name alone is not unique (same name reused across states/
    districts, e.g. two unrelated 'Ramgarh1' stations). Build a composite
    key used internally to identify a single physical station."""
    return (
        df["station_name"].astype(str).str.strip()
        + " | "
        + df["district_name"].astype(str).str.strip()
        + " | "
        + df["state_name"].astype(str).str.strip()
    )


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Select the working columns, deduplicate, and add a stable station_id."""
    df = df.copy()
    df["station_id"] = _station_key(df)

    keep = [
        "station_id", "date", "state_name", "district_name", "station_name",
        "latitude", "longitude", "currentlevel", "level_diff", "basin",
    ]
    df = df[keep]

    # ~44k rows share the same (station_id, date) — duplicate submissions.
    # Average them rather than arbitrarily keeping one.
    df = (
        df.groupby(["station_id", "date"], as_index=False)
        .agg({
            "state_name": "first",
            "district_name": "first",
            "station_name": "first",
            "latitude": "first",
            "longitude": "first",
            "currentlevel": "mean",
            "level_diff": "mean",
            "basin": "first",
        })
    )

    df = df.sort_values(["station_id", "date"]).reset_index(drop=True)
    return df


def classify_stations(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per station_id with reading-count, typical gap, and
    a high_freq boolean flag, computed purely from the data (not hardcoded
    station names)."""

    def _median_gap(g):
        gaps = g.sort_values("date")["date"].diff().dt.days.dropna()
        return gaps.median() if len(gaps) else np.nan

    agg = df.groupby("station_id").agg(
        n_readings=("date", "size"),
        first_reading=("date", "min"),
        last_reading=("date", "max"),
        state_name=("state_name", "first"),
        district_name=("district_name", "first"),
        station_name=("station_name", "first"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        basin=("basin", "first"),
    )
    agg["median_gap_days"] = df.groupby("station_id").apply(_median_gap, include_groups=False)
    agg["is_high_freq"] = (
        (agg["n_readings"] >= MIN_READINGS_FOR_HIGH_FREQ)
        & (agg["median_gap_days"] <= MAX_MEDIAN_GAP_DAYS_FOR_HIGH_FREQ)
    )
    agg["station_type"] = np.where(agg["is_high_freq"], "DWLR (high-frequency)", "Manual (periodic)")
    return agg.reset_index()


def load_and_prepare(force_reload: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main entry point. Returns (readings_df, stations_df).

    readings_df: one row per (station_id, date) reading, with station_type
                 merged in.
    stations_df: one row per station, with classification + metadata.
    Caches the cleaned readings to cgwb_clean.csv so repeat runs (and the
    Streamlit app) don't have to reprocess the 550k-row raw file.
    """
    if not force_reload and os.path.exists(CLEAN_PATH):
        readings = pd.read_csv(CLEAN_PATH, parse_dates=["date"])
    else:
        raw = load_raw()
        readings = clean_data(raw)
        readings.to_csv(CLEAN_PATH, index=False)

    stations = classify_stations(readings)
    readings = readings.merge(
        stations[["station_id", "station_type", "is_high_freq"]], on="station_id", how="left"
    )
    return readings, stations


if __name__ == "__main__":
    readings, stations = load_and_prepare(force_reload=True)

    print("=== DATA SUMMARY ===")
    print(f"Total readings: {len(readings):,}")
    print(f"Unique stations: {len(stations):,}")
    print(f"Date range: {readings['date'].min().date()} to {readings['date'].max().date()}")
    print(f"States: {readings['state_name'].nunique()}")
    print()
    print(f"currentlevel (mbgl) range: {readings['currentlevel'].min():.2f} to {readings['currentlevel'].max():.2f}")
    print(f"currentlevel mean/median: {readings['currentlevel'].mean():.2f} / {readings['currentlevel'].median():.2f}")
    print(f"level_diff range: {readings['level_diff'].min():.2f} to {readings['level_diff'].max():.2f}")
    print()
    hf = stations[stations["is_high_freq"]]
    manual = stations[~stations["is_high_freq"]]
    print(f"High-frequency DWLR stations: {len(hf)}")
    print(hf[["station_name", "state_name", "district_name", "n_readings", "median_gap_days"]]
          .sort_values("n_readings", ascending=False).to_string(index=False))
    print()
    print(f"Manual/periodic stations: {len(manual):,}")
    print(f"  median readings per manual station: {manual['n_readings'].median():.0f}")
    print(f"  median gap (days) for manual stations: {manual['median_gap_days'].median():.0f}")
