"""
Real-time Groundwater Resource Evaluation using DWLR Data
SIH prototype for Ministry of Jal Shakti / CGWB.

This file is being built up feature-by-feature; each `st.cache_*`
pipeline stage below is shared by every tab as more get added.
"""

import folium
import pandas as pd
import streamlit as st
from folium.plugins import FastMarkerCluster
from streamlit_folium import st_folium

from classifier import FEATURE_COLUMNS, assign_labels, build_features, fit_production_model, predict_latest_status
from data_loader import load_and_prepare
from sensor_health import get_clean_readings, run_sensor_health

st.set_page_config(page_title="Groundwater Resource Evaluation", layout="wide", page_icon="\U0001F4A7")

DATA_AS_OF = "31 March 2023"

STATUS_COLORS = {
    "Safe": "#2ecc71",
    "Semi-critical": "#f1c40f",
    "Critical": "#e67e22",
    "Over-exploited": "#e74c3c",
}
HEALTH_COLORS = {
    "Normal": "#2ecc71",
    "Anomaly Detected": "#f1c40f",
    "Possible Sensor Fault": "#e74c3c",
    "Offline": "#7f8c8d",
}


@st.cache_data(show_spinner="Loading CGWB readings...")
def _load_data():
    readings, stations = load_and_prepare()
    return readings, stations


@st.cache_data(show_spinner="Running sensor health checks...")
def _sensor_health(readings, stations):
    readings_status, health = run_sensor_health(readings, stations)
    return readings_status, health


@st.cache_data(show_spinner="Building classifier features...")
def _features_and_labels(readings_status):
    clean = get_clean_readings(readings_status)
    features = build_features(clean)
    labeled = assign_labels(features)
    return labeled


@st.cache_resource(show_spinner="Training groundwater status model...")
def _train_model(labeled):
    return fit_production_model(labeled, FEATURE_COLUMNS)


@st.cache_data(show_spinner="Scoring latest station status...")
def _latest_status(labeled, _model):
    return predict_latest_status(labeled, _model, FEATURE_COLUMNS)


@st.cache_data(show_spinner=False)
def build_station_master(stations, health, latest_status):
    """One row per station: metadata + sensor health + latest predicted
    groundwater status. Drives the map and (later) other views."""
    df = stations.merge(
        health[["station_id", "health_status", "last_reading_date"]], on="station_id", how="left"
    )
    df = df.merge(
        latest_status[["station_id", "currentlevel", "trend_m_per_year", "recharge_m", "predicted_status", "date"]]
        .rename(columns={"date": "status_as_of"}),
        on="station_id",
        how="left",
    )
    return df


@st.cache_resource(show_spinner=False)
def load_pipeline():
    readings, stations = _load_data()
    readings_status, health = _sensor_health(readings, stations)
    labeled = _features_and_labels(readings_status)
    model = _train_model(labeled)
    latest = _latest_status(labeled, model)
    master = build_station_master(stations, health, latest)
    return {
        "readings": readings,
        "stations": stations,
        "readings_status": readings_status,
        "health": health,
        "labeled": labeled,
        "model": model,
        "latest": latest,
        "master": master,
    }


def render_map(master: pd.DataFrame):
    st.subheader("Station Map")
    st.caption(
        f"Data current as of {DATA_AS_OF} (fixed historical CGWB export used for this prototype). "
        "Marker color = groundwater status; DWLR stations are shown as pins, manual stations as clustered dots."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        states = sorted(master["state_name"].dropna().unique())
        selected_states = st.multiselect("State", states, default=[])
    with col2:
        station_type = st.radio("Station type", ["All", "DWLR (high-frequency)", "Manual (periodic)"], horizontal=True)
    with col3:
        statuses = list(STATUS_COLORS.keys())
        selected_statuses = st.multiselect("Groundwater status", statuses, default=statuses)

    filtered = master.copy()
    if selected_states:
        filtered = filtered[filtered["state_name"].isin(selected_states)]
    if station_type != "All":
        filtered = filtered[filtered["station_type"] == station_type]
    if selected_statuses:
        filtered = filtered[filtered["predicted_status"].isin(selected_statuses)]

    st.caption(f"Showing {len(filtered):,} of {len(master):,} stations")

    if filtered.empty:
        st.warning("No stations match the current filters.")
        return

    center_lat, center_lon = filtered["latitude"].mean(), filtered["longitude"].mean()
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=5, tiles="CartoDB positron")

    dwlr = filtered[filtered["is_high_freq"]]
    manual = filtered[~filtered["is_high_freq"]]

    def popup_html(row) -> str:
        status = row["predicted_status"] if pd.notna(row["predicted_status"]) else "Unknown"
        level = f"{row['currentlevel']:.2f} m bgl" if pd.notna(row["currentlevel"]) else "N/A"
        last_date = row["last_reading_date"].date() if pd.notna(row["last_reading_date"]) else "N/A"
        return (
            f"<b>{row['station_name']}</b><br>"
            f"{row['district_name']}, {row['state_name']}<br>"
            f"Type: {row['station_type']}<br>"
            f"Current level: {level}<br>"
            f"Status: <b style='color:{STATUS_COLORS.get(status, '#333')}'>{status}</b><br>"
            f"Sensor health: <b style='color:{HEALTH_COLORS.get(row['health_status'], '#333')}'>{row['health_status']}</b><br>"
            f"Last reading: {last_date}"
        )

    # DWLR stations: kept ungrouped (only ~23 of them) so they always
    # stand out, with a distinct icon from manual stations.
    for _, row in dwlr.iterrows():
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(popup_html(row), max_width=300),
            tooltip=f"[DWLR] {row['station_name']}",
            icon=folium.Icon(
                color="darkblue" if row["health_status"] == "Normal" else "gray",
                icon="bolt",
                prefix="fa",
            ),
        ).add_to(fmap)

    # Manual stations: far too many (~24k) to build as individual
    # Python folium.Marker objects (that took ~90s and made every
    # filter change painfully slow). FastMarkerCluster instead ships
    # the raw data as one JSON blob and builds markers in JS on the
    # client, which is orders of magnitude faster to construct.
    if not manual.empty:
        cluster_data = [
            [
                row["latitude"],
                row["longitude"],
                popup_html(row),
                STATUS_COLORS.get(row["predicted_status"], "#999999") if pd.notna(row["predicted_status"]) else "#999999",
            ]
            for _, row in manual.iterrows()
        ]
        callback = """
            function (row) {
                var icon = L.divIcon({
                    html: '<div style="background:' + row[3] + ';width:11px;height:11px;border-radius:50%;border:1px solid rgba(0,0,0,0.4);"></div>',
                    className: '',
                    iconSize: [11, 11],
                });
                var marker = L.marker(new L.LatLng(row[0], row[1]), {icon: icon});
                marker.bindPopup(row[2]);
                return marker;
            }
        """
        FastMarkerCluster(data=cluster_data, callback=callback, name="Manual stations").add_to(fmap)

    st_folium(fmap, width=None, height=600, returned_objects=[])


def main():
    st.title("Real-time Groundwater Resource Evaluation")
    st.caption("Prototype using CGWB DWLR + manual monitoring data | Ministry of Jal Shakti")

    pipeline = load_pipeline()
    render_map(pipeline["master"])


if __name__ == "__main__":
    main()
