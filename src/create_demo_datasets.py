
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

# --------------------------------------------------
# INPUT FILES
# --------------------------------------------------

cyclone_file = (
    BASE_DIR / "data" / "cyclone_test_2022_2025.csv"
)

negative_file = (
    BASE_DIR / "outputs" / "test_negative_era5.csv"
)

# --------------------------------------------------
# 1. CREATE ANOTHER REAL CYCLONE CSV
# --------------------------------------------------

df = pd.read_csv(cyclone_file)

df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"], errors="coerce"
)

# Exclude Mocha
other_storms = df[
    df["NAME"].astype(str).str.upper() != "MOCHA"
].copy()

# Choose the storm with the most observations
storm_counts = (
    other_storms.groupby(["SID", "NAME"])
    .size()
    .sort_values(ascending=False)
)

sid, storm_name = storm_counts.index[0]

cyclone_demo = other_storms[
    other_storms["SID"] == sid
].sort_values("ISO_TIME").copy()

cyclone_demo.to_csv(
    BASE_DIR / "data" / "second_cyclone_demo.csv",
    index=False
)

print("SECOND CYCLONE CSV CREATED")
print("Cyclone:", storm_name)
print("SID:", sid)
print("Observations:", len(cyclone_demo))


# --------------------------------------------------
# 2. CREATE NO-CYCLONE CSV
# --------------------------------------------------

negative = pd.read_csv(negative_file)

# Select 20 actual negative ERA5 samples
negative = negative.sample(
    n=min(20, len(negative)),
    random_state=42
).copy()

negative.to_csv(
    BASE_DIR / "data" / "no_cyclone_demo.csv",
    index=False
)

print("\nNO-CYCLONE CSV CREATED")
print("Negative samples:", len(negative))
print("Source: held-out negative ERA5 samples")

print("\n================================")
print("DEMO DATASETS CREATED")
print("================================")
print("1. data/mocha_historical.csv")
print("2. data/second_cyclone_demo.csv")
print("3. data/no_cyclone_demo.csv")
