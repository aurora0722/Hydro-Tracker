"""
Groundwater status classification: Safe / Semi-critical / Critical /
Over-exploited, via a trained RandomForestClassifier.

WHY DEPTH THRESHOLDS, AND WHY THEY AREN'T THE WHOLE STORY
-----------------------------------------------------------
CGWB's official categorisation is "stage of groundwater extraction"
(annual extraction / net annual recharge), not depth alone. We don't
have per-station extraction data here, so — as is standard practice in
many state groundwater atlases when extraction data is unavailable —
we use depth-to-water as a proxy for aquifer stress: a deeper water
table generally means more historical drawdown relative to recharge.
Base cutoffs (metres below ground level):
    <5m    -> Safe            5-10m  -> Semi-critical
    10-20m -> Critical         >20m  -> Over-exploited
These roughly track CGWB district groundwater report conventions and
are adjustable constants below.

Depth alone is a static snapshot, though — two stations at the same
9m depth are not equally "at risk" if one is rising 2m/year and the
other is falling 2m/year. So the *training* label additionally nudges
the base category by one step using the station's own trend at that
point in time (this is deliberately analogous to what "stage of
extraction" is trying to capture: is the aquifer's balance getting
better or worse). See TREND_WORSEN_THRESHOLD / TREND_IMPROVE_THRESHOLD
below.

This means the label is NOT a pure function of currentlevel alone, so
a model that only looks at currentlevel cannot perfectly reproduce it
— which is exactly the "is it actually learning, or just memorizing a
lookup table" check requested. See the ablation comparison in
`__main__`.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from recharge import compute_recharge_events

CATEGORIES = ["Safe", "Semi-critical", "Critical", "Over-exploited"]

# Base thresholds on currentlevel (mbgl). See module docstring.
DEPTH_THRESHOLDS = {"Safe": 5.0, "Semi-critical": 10.0, "Critical": 20.0}

# Trend adjustment: trend_m_per_year > +1.0 (water table deepening by
# more than 1m/year) nudges the label one category worse; < -1.0
# (rising more than 1m/year, i.e. recovering) nudges it one category
# better. +-1m/year is a meaningful, not-just-noise rate of change for
# an annual comparison.
TREND_WORSEN_THRESHOLD = 1.0
TREND_IMPROVE_THRESHOLD = -1.0

FEATURE_COLUMNS = ["currentlevel", "trend_m_per_year", "recharge_m", "month", "quarter"]


def base_label_from_level(level: float) -> str:
    if level < DEPTH_THRESHOLDS["Safe"]:
        return "Safe"
    if level < DEPTH_THRESHOLDS["Semi-critical"]:
        return "Semi-critical"
    if level < DEPTH_THRESHOLDS["Critical"]:
        return "Critical"
    return "Over-exploited"


def build_features(clean_readings: pd.DataFrame, specific_yield_overrides: dict | None = None) -> pd.DataFrame:
    """Builds the model's feature table from Normal-only readings.
    Each row is one reading (excluding each station's very first, since
    trend/recharge need a prior reading to compute)."""
    events = compute_recharge_events(clean_readings, specific_yield_overrides)
    df = events.copy()

    # Signed rate of change (unlike recharge's clipped rise_m): positive
    # = getting deeper (worse), negative = getting shallower (better).
    df["signed_diff_m"] = df["currentlevel"] - df["prev_level"]

    # Annualizing a short interval (x365) makes noise explode: manual
    # stations sometimes have just a few days between two readings, so
    # an ordinary-sized jump becomes an absurd "10,000 m/year" rate once
    # extrapolated. EMPIRICALLY 90% of point rates are already under 20
    # m/yr; the tail reaches into the thousands. No real aquifer
    # sustains anywhere near that annually, so this is a short-interval
    # extrapolation artifact, not signal. Clip to a still-generous
    # +/-25 m/yr (well beyond any realistically sustained rate) before
    # smoothing, so a single short-gap reading pair can't dominate.
    POINT_RATE_CLIP_M_PER_YEAR = 25.0
    df["point_rate_m_per_year"] = (df["signed_diff_m"] / df["days_elapsed"] * 365).clip(
        -POINT_RATE_CLIP_M_PER_YEAR, POINT_RATE_CLIP_M_PER_YEAR
    )

    # Smooth the point-to-point rate with a short trailing rolling mean
    # per station so a single noisy reading doesn't dominate the trend.
    df["trend_m_per_year"] = df.groupby("station_id")["point_rate_m_per_year"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )

    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    return df


def assign_labels(features_df: pd.DataFrame) -> pd.DataFrame:
    df = features_df.copy()
    df["base_label"] = df["currentlevel"].apply(base_label_from_level)

    base_idx = df["base_label"].map(CATEGORIES.index)
    adjustment = np.where(
        df["trend_m_per_year"] > TREND_WORSEN_THRESHOLD, 1,
        np.where(df["trend_m_per_year"] < TREND_IMPROVE_THRESHOLD, -1, 0),
    )
    adjusted_idx = (base_idx + adjustment).clip(0, len(CATEGORIES) - 1)
    df["label"] = adjusted_idx.map(lambda i: CATEGORIES[i])
    df["label_was_adjusted"] = df["label"] != df["base_label"]
    return df


def train_classifier(
    labeled_df: pd.DataFrame, feature_columns: list[str] = FEATURE_COLUMNS, random_state: int = 42
) -> dict:
    """Trains a RandomForestClassifier and returns a dict of the fitted
    model plus validation results (random split, temporal split, and
    cross-validation), so accuracy claims are backed by more than one
    kind of check."""
    X = labeled_df[feature_columns]
    y = labeled_df["label"]

    # --- Standard stratified random split ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)
    model = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=random_state, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    random_split_accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=CATEGORIES)

    # --- 5-fold cross-validation on the full labeled set ---
    cv_scores = cross_val_score(
        RandomForestClassifier(n_estimators=200, max_depth=14, random_state=random_state, n_jobs=-1),
        X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state), n_jobs=-1,
    )

    # --- Temporal holdout: train on years <=2020, test on 2021+.
    # This is the stronger test — it checks the model generalizes to
    # DATA IT HAS NEVER SEEN FROM A LATER TIME PERIOD, not just an
    # interpolated random slice, which is a much better proxy for how
    # it'd behave on tomorrow's readings. ---
    train_mask = labeled_df["date"].dt.year <= 2020
    test_mask = labeled_df["date"].dt.year > 2020
    temporal_accuracy = None
    if train_mask.sum() > 100 and test_mask.sum() > 100:
        temporal_model = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=random_state, n_jobs=-1)
        temporal_model.fit(X[train_mask], y[train_mask])
        temporal_pred = temporal_model.predict(X[test_mask])
        temporal_accuracy = accuracy_score(y[test_mask], temporal_pred)

    return {
        "model": model,
        "feature_columns": feature_columns,
        "random_split_accuracy": random_split_accuracy,
        "classification_report": report,
        "confusion_matrix": cm,
        "cv_scores": cv_scores,
        "temporal_accuracy": temporal_accuracy,
        "feature_importances": dict(zip(feature_columns, model.feature_importances_)),
        "X_test": X_test,
        "y_test": y_test,
    }


def predict_status(model: RandomForestClassifier, feature_row: pd.DataFrame) -> np.ndarray:
    return model.predict(feature_row)


def fit_production_model(
    labeled_df: pd.DataFrame, feature_columns: list[str] = FEATURE_COLUMNS, random_state: int = 42
) -> RandomForestClassifier:
    """Single fit on ALL labeled data for actual predictions (the app).
    The held-out/CV/temporal splits in train_classifier are for
    reporting validation numbers, not for the model that ships."""
    model = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=random_state, n_jobs=-1)
    model.fit(labeled_df[feature_columns], labeled_df["label"])
    return model


def predict_latest_status(
    labeled_df: pd.DataFrame, model: RandomForestClassifier, feature_columns: list[str] = FEATURE_COLUMNS
) -> pd.DataFrame:
    """One row per station: its most recent Normal reading, with the
    model's predicted current status. Used to drive the map/dashboard,
    which show each station's latest known state, not every historical
    reading."""
    latest = labeled_df.sort_values("date").groupby("station_id").tail(1).copy()
    latest["predicted_status"] = model.predict(latest[feature_columns])
    return latest


def noise_robustness_check(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    level_noise_std: float = 0.15,
    trend_noise_std: float = 0.5,
    random_state: int = 42,
) -> float:
    """Perturbs currentlevel/trend in the test set with plausible sensor
    noise (+-15cm reading jitter, +-0.5 m/year trend estimation noise)
    and re-scores. Because the training labels are a *deterministic*
    rule of currentlevel+trend (no noise), a random-split or CV score
    alone can hit 100% just by recovering that exact rule — this isn't
    overfitting, it's the model correctly learning a noise-free
    boundary. This check answers the more practically useful question:
    how much does accuracy degrade once inputs look like real,
    slightly-imprecise field readings?"""
    rng = np.random.default_rng(random_state)
    X_noisy = X_test.copy()
    if "currentlevel" in X_noisy.columns:
        X_noisy["currentlevel"] = X_noisy["currentlevel"] + rng.normal(0, level_noise_std, size=len(X_noisy))
    if "trend_m_per_year" in X_noisy.columns:
        X_noisy["trend_m_per_year"] = X_noisy["trend_m_per_year"] + rng.normal(0, trend_noise_std, size=len(X_noisy))
    noisy_pred = model.predict(X_noisy)
    return accuracy_score(y_test, noisy_pred)


if __name__ == "__main__":
    from data_loader import load_and_prepare
    from sensor_health import run_sensor_health, get_clean_readings

    readings, stations = load_and_prepare()
    readings_status, health = run_sensor_health(readings, stations)
    clean = get_clean_readings(readings_status)

    features = build_features(clean)
    labeled = assign_labels(features)

    print("=== LABEL DISTRIBUTION ===")
    print(labeled["label"].value_counts())
    print(f"\nFraction of rows where trend adjusted the base threshold label: {labeled['label_was_adjusted'].mean()*100:.1f}%")

    print("\n=== TRAINING FULL MODEL (currentlevel + trend + recharge + season) ===")
    results = train_classifier(labeled)
    print(f"Random 80/20 stratified split accuracy: {results['random_split_accuracy']*100:.2f}%")
    print(f"5-fold cross-validation accuracy: {results['cv_scores'].mean()*100:.2f}% (+/- {results['cv_scores'].std()*100:.2f}%)")
    if results["temporal_accuracy"] is not None:
        print(f"Temporal holdout accuracy (train <=2020, test 2021+): {results['temporal_accuracy']*100:.2f}%")
    print("\nClassification report (random split test set):")
    print(results["classification_report"])
    print("Confusion matrix (rows=actual, cols=predicted), order:", CATEGORIES)
    print(results["confusion_matrix"])
    print("\nFeature importances:")
    for feat, imp in sorted(results["feature_importances"].items(), key=lambda x: -x[1]):
        print(f"  {feat:20s} {imp*100:5.1f}%")

    print("\n=== ABLATION: does the model actually use trend, or just memorize currentlevel? ===")
    level_only_results = train_classifier(labeled, feature_columns=["currentlevel"])
    print(f"currentlevel-ONLY model random-split accuracy: {level_only_results['random_split_accuracy']*100:.2f}%")
    print(f"Full-feature model random-split accuracy:      {results['random_split_accuracy']*100:.2f}%")

    # Accuracy specifically on the rows where the label required trend
    # info to get right (i.e. the base threshold alone would be wrong).
    X_test_full = labeled[FEATURE_COLUMNS]
    y_true_all = labeled["label"]
    level_only_model = level_only_results["model"]
    full_model = results["model"]
    adjusted_mask = labeled["label_was_adjusted"]
    if adjusted_mask.sum() > 0:
        acc_level_only_on_adjusted = accuracy_score(
            y_true_all[adjusted_mask], level_only_model.predict(labeled.loc[adjusted_mask, ["currentlevel"]])
        )
        acc_full_on_adjusted = accuracy_score(
            y_true_all[adjusted_mask], full_model.predict(labeled.loc[adjusted_mask, FEATURE_COLUMNS])
        )
        print(f"\nOn the {adjusted_mask.sum():,} rows where trend changed the label away from the pure depth threshold:")
        print(f"  currentlevel-ONLY model accuracy: {acc_level_only_on_adjusted*100:.2f}% (expected to struggle - it can't see trend)")
        print(f"  Full-feature model accuracy:      {acc_full_on_adjusted*100:.2f}% (should be much higher - it uses trend)")

    print("\n=== NOISE ROBUSTNESS CHECK ===")
    print("Training labels are a deterministic rule of currentlevel+trend (no noise),")
    print("so clean-split accuracy above can legitimately hit 100% just by recovering")
    print("that exact rule. This is a more realistic stress test: perturb the test set")
    print("with plausible sensor noise (+/-15cm on currentlevel, +/-0.5 m/yr on trend)")
    print("and see how much accuracy actually degrades.")
    noisy_acc = noise_robustness_check(full_model, results["X_test"], results["y_test"])
    print(f"Accuracy under simulated sensor noise: {noisy_acc*100:.2f}% (vs {results['random_split_accuracy']*100:.2f}% clean)")

    print("\n=== SAMPLE PREDICTIONS ===")
    sample = labeled.sample(10, random_state=1)[["station_id", "date", "currentlevel", "trend_m_per_year", "recharge_m", "label"]]
    sample["predicted"] = full_model.predict(labeled.loc[sample.index, FEATURE_COLUMNS])
    print(sample.to_string(index=False))
