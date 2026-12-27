
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

print("===== TEST DATA PREPARATION =====")

# Load positive test samples
positive = pd.read_csv(
    DATA_DIR / "cyclone_test_2022_2025.csv"
)

positive["cyclone_label"] = 1

# Load negative test samples
negative = pd.read_csv(
    OUTPUT_DIR / "test_negative_era5.csv"
)

negative["cyclone_label"] = 0

print("Positive samples:", len(positive))
print("Negative samples:", len(negative))


# Feature engineering
def prepare_features(df):

    df = df.copy()

    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])

    numeric_columns = [
        "LAT", "LON", "u10", "v10",
        "t2m", "d2m", "msl"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df["wind_speed"] = np.sqrt(
        df["u10"]**2 + df["v10"]**2
    )

    df["t2m_C"] = df["t2m"] - 273.15
    df["d2m_C"] = df["d2m"] - 273.15

    df["temp_dewpoint_diff"] = (
        df["t2m_C"] - df["d2m_C"]
    )

    df["msl_hPa"] = df["msl"] / 100

    month = df["ISO_TIME"].dt.month

    df["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    return df


positive = prepare_features(positive)
negative = prepare_features(negative)

# Same 11 features used in training
FEATURES = [
    "LAT", "LON", "u10", "v10",
    "wind_speed", "t2m_C", "d2m_C",
    "temp_dewpoint_diff", "msl_hPa",
    "month_sin", "month_cos"
]

positive = positive[FEATURES + ["cyclone_label"]]
negative = negative[FEATURES + ["cyclone_label"]]

# Combine and shuffle
test = pd.concat(
    [positive, negative],
    ignore_index=True
)

test = test.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Quality checks
print("\n===== TEST DATASET RESULTS =====")

print("Total samples:", len(test))
print("Positive:", (test["cyclone_label"] == 1).sum())
print("Negative:", (test["cyclone_label"] == 0).sum())

print("\nMissing values:")
print(test[FEATURES].isnull().sum())

print("\nDuplicate rows:", test.duplicated().sum())

# Save
output_file = OUTPUT_DIR / "test_detection.csv"

test.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nTEST DATA PREPARATION COMPLETED!")
