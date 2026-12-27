
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

print("===== VALIDATION DATA PREPARATION =====")

# ------------------------------------------
# 1. LOAD POSITIVE VALIDATION DATA
# ------------------------------------------

positive = pd.read_csv(
    DATA_DIR / "cyclone_validation_2019_2021.csv"
)

positive["cyclone_label"] = 1

# ------------------------------------------
# 2. LOAD NEGATIVE VALIDATION DATA
# ------------------------------------------

negative = pd.read_csv(
    OUTPUT_DIR / "validation_negative_era5.csv"
)

negative["cyclone_label"] = 0

print("Positive samples:", len(positive))
print("Negative samples:", len(negative))

# ------------------------------------------
# 3. FEATURE ENGINEERING
# ------------------------------------------

def prepare_features(df):

    df = df.copy()

    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])

    numeric_columns = [
        "LAT", "LON", "u10", "v10",
        "t2m", "d2m", "msl"
    ]

    for col in numeric_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df["wind_speed"] = np.sqrt(
        df["u10"] ** 2 + df["v10"] ** 2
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

# ------------------------------------------
# 4. SELECT SAME 11 TRAINING FEATURES
# ------------------------------------------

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
    "month_sin",
    "month_cos"
]

positive = positive[FEATURES + ["cyclone_label"]]
negative = negative[FEATURES + ["cyclone_label"]]

# ------------------------------------------
# 5. COMBINE AND SHUFFLE
# ------------------------------------------

validation = pd.concat(
    [positive, negative],
    ignore_index=True
)

validation = validation.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ------------------------------------------
# 6. DATA QUALITY REPORT
# ------------------------------------------

print("\n===== VALIDATION DATASET =====")

print("Total samples:", len(validation))
print("Positive:", (validation["cyclone_label"] == 1).sum())
print("Negative:", (validation["cyclone_label"] == 0).sum())

print("\nFeatures:", FEATURES)

print("\nMissing values:")
print(validation[FEATURES].isnull().sum())

print("\nDuplicate rows:", validation.duplicated().sum())

# ------------------------------------------
# 7. SAVE VALIDATION DATASET
# ------------------------------------------

output_file = OUTPUT_DIR / "validation_detection.csv"

validation.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nVALIDATION PREPARATION COMPLETED!")
