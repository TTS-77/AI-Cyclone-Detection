
from pathlib import Path
import pandas as pd
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

print("===== CYCLONE DETECTION DATA PREPARATION =====")

# Load positive training samples
train_pos = pd.read_csv(
    DATA_DIR / "cyclone_train_2000_2018.csv"
)

train_pos["cyclone_label"] = 1

# Load all 13 negative batches
negative_files = sorted(
    DATA_DIR.glob("train_neg_batch_*.csv")
)

print("Negative batch files found:", len(negative_files))

if len(negative_files) != 13:
    raise ValueError("Expected 13 negative training batches.")

train_neg = pd.concat(
    [pd.read_csv(file) for file in negative_files],
    ignore_index=True
)

train_neg["cyclone_label"] = 0

# Feature preparation
def prepare_features(df):

    data = df.copy()

    data["ISO_TIME"] = pd.to_datetime(data["ISO_TIME"])

    numeric_columns = [
        "LAT", "LON", "u10", "v10",
        "t2m", "d2m", "msl"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data["wind_speed"] = np.sqrt(
        data["u10"]**2 + data["v10"]**2
    )

    data["t2m_C"] = data["t2m"] - 273.15
    data["d2m_C"] = data["d2m"] - 273.15

    data["temp_dewpoint_diff"] = (
        data["t2m_C"] - data["d2m_C"]
    )

    data["msl_hPa"] = data["msl"] / 100

    month = data["ISO_TIME"].dt.month

    data["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    return data


train_pos = prepare_features(train_pos)
train_neg = prepare_features(train_neg)

# Selected ML features
DETECTION_FEATURES = [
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

# Select features and labels
train_pos = train_pos[
    DETECTION_FEATURES + ["cyclone_label"]
]

train_neg = train_neg[
    DETECTION_FEATURES + ["cyclone_label"]
]

# Combine datasets
train_detection = pd.concat(
    [train_pos, train_neg],
    ignore_index=True
)

# Shuffle
train_detection = train_detection.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save dataset
output_file = OUTPUT_DIR / "train_detection.csv"

train_detection.to_csv(
    output_file,
    index=False
)

# Results
print("\n===== PREPARATION RESULTS =====")
print("Positive samples:", len(train_pos))
print("Negative samples:", len(train_neg))
print("Total samples:", len(train_detection))
print("Number of features:", len(DETECTION_FEATURES))

print("\nMissing values:")
print(
    train_detection[DETECTION_FEATURES]
    .isnull().sum()
)

print("\nSaved to:", output_file)
print("\nDATA PREPARATION COMPLETED!")
