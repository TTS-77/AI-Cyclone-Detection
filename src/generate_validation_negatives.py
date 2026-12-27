
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

print("===== GENERATING VALIDATION NEGATIVES =====")

# Load all cyclone tracks
train_df = pd.read_csv(DATA_DIR / "cyclone_train_2000_2018.csv")
val_df = pd.read_csv(DATA_DIR / "cyclone_validation_2019_2021.csv")
test_df = pd.read_csv(DATA_DIR / "cyclone_test_2022_2025.csv")

all_tracks = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

all_tracks["ISO_TIME"] = pd.to_datetime(all_tracks["ISO_TIME"])

# Prepare track coordinates
track_points = all_tracks[
    ["ISO_TIME", "LAT", "LON"]
].dropna().copy()

track_points["lat_rad"] = np.radians(track_points["LAT"])
track_points["lon_rad"] = np.radians(track_points["LON"])

# Build spatial trees
trees = {}

for timestamp, group in track_points.groupby("ISO_TIME"):

    coords = group[["lat_rad", "lon_rad"]].values

    trees[timestamp] = BallTree(
        coords,
        metric="haversine"
    )

print("Timestamp trees created:", len(trees))

# Generate validation negatives
rng = np.random.default_rng(123)
negatives = []

for _, row in val_df.iterrows():

    timestamp = pd.Timestamp(row["ISO_TIME"])
    tree = trees.get(timestamp)

    if tree is None:
        continue

    for attempt in range(100):

        lat = rng.uniform(0.5, 29.5)
        lon = rng.uniform(40.5, 99.5)

        point = np.array([[
            np.radians(lat),
            np.radians(lon)
        ]])

        distance_rad, _ = tree.query(point, k=1)

        distance_km = distance_rad[0][0] * 6371

        if distance_km >= 500:

            negatives.append({
                "ISO_TIME": timestamp,
                "LAT": lat,
                "LON": lon,
                "cyclone_label": 0
            })

            break

val_neg = pd.DataFrame(negatives)

# Save
output_file = OUTPUT_DIR / "validation_negative_points.csv"

val_neg.to_csv(output_file, index=False)

print("\n===== RESULTS =====")
print("Expected negatives:", len(val_df))
print("Generated negatives:", len(val_neg))
print("Saved:", output_file)

print("\nVALIDATION NEGATIVE GENERATION COMPLETED!")
