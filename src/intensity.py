
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "final_wind_intensity_model.pkl"
IMPUTER_PATH = MODEL_DIR / "wind_intensity_imputer.pkl"
SCALER_PATH = MODEL_DIR / "wind_intensity_scaler.pkl"

FEATURES = [
    "LAT",
    "LON",
    "u10",
    "v10",
    "wind_speed",
    "t2m_C",
    "d2m_C",
    "temp_dewpoint_diff",
    "msl_hPa",
    "sst_C",
    "movement_speed_kmh",
    "cyclone_age_hours",
    "month_sin",
    "month_cos"
]


def load_intensity_model():
    model = joblib.load(MODEL_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, imputer, scaler


def prepare_intensity_features(observations):
    """
    Prepare features using the same calculations as the
    original dataset preparation notebooks.

    observations must contain a chronological sequence
    for one cyclone, including SID, ISO_TIME, LAT, LON,
    u10, v10, t2m, d2m, msl and sst.
    """

    required = [
        "SID", "ISO_TIME", "LAT", "LON",
        "u10", "v10", "t2m", "d2m", "msl", "sst"
    ]

    missing = [col for col in required if col not in observations.columns]

    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    df = observations.copy()

    if df.empty:
        raise ValueError("No cyclone observations supplied.")

    if df["SID"].nunique() != 1:
        raise ValueError("Supply observations for one cyclone SID only.")

    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])
    df = df.sort_values("ISO_TIME").reset_index(drop=True)

    # ERA5 feature calculations
    df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)
    df["t2m_C"] = df["t2m"] - 273.15
    df["d2m_C"] = df["d2m"] - 273.15
    df["sst_C"] = df["sst"] - 273.15
    df["msl_hPa"] = df["msl"] / 100

    df["temp_dewpoint_diff"] = df["t2m_C"] - df["d2m_C"]

    # Cyclone age: elapsed time since first observation
    first_time = df["ISO_TIME"].min()
    df["cyclone_age_hours"] = (
        df["ISO_TIME"] - first_time
    ).dt.total_seconds() / 3600

    # Month cyclic encoding
    month = df["ISO_TIME"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    # Movement speed: same Haversine calculation as notebook
    df["prev_lat"] = df["LAT"].shift(1)
    df["prev_lon"] = df["LON"].shift(1)
    df["prev_time"] = df["ISO_TIME"].shift(1)

    df["time_diff_hours"] = (
        df["ISO_TIME"] - df["prev_time"]
    ).dt.total_seconds() / 3600

    lat1 = np.radians(df["prev_lat"])
    lat2 = np.radians(df["LAT"])
    dlat = np.radians(df["LAT"] - df["prev_lat"])
    dlon = np.radians(df["LON"] - df["prev_lon"])

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    earth_radius = 6371

    df["movement_distance_km"] = (
        2 * earth_radius * np.arcsin(np.sqrt(a))
    )

    df["movement_speed_kmh"] = (
        df["movement_distance_km"] / df["time_diff_hours"]
    )

    return df


def estimate_intensity(observations):
    """
    Estimate wind intensity for the latest observation.

    Returns predicted wind speed in knots and km/h.
    """

    df = prepare_intensity_features(observations)

    latest = df.iloc[[-1]][FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    model, imputer, scaler = load_intensity_model()

    processed = imputer.transform(latest)
    processed = scaler.transform(processed)

    prediction = float(model.predict(processed)[0])

    return {
        "predicted_wind_knots": prediction,
        "predicted_wind_kmh": prediction * 1.852
    }
