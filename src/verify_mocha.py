
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

file_path = BASE_DIR / "data" / "mocha_historical.csv"

df = pd.read_csv(file_path)

print("===== CYCLONE MOCHA DATA VERIFICATION =====")

print("\nTotal observations:", len(df))

print("\nAvailable columns:")
print(df.columns.tolist())

required = [
    "SID", "ISO_TIME", "LAT", "LON",
    "u10", "v10", "t2m", "d2m",
    "msl", "sst", "USA_WIND"
]

print("\nRequired column verification:")

for col in required:
    if col in df.columns:
        print(f"{col}: PRESENT")
    else:
        print(f"{col}: MISSING")

print("\nMissing values:")
print(df[ [c for c in required if c in df.columns] ].isnull().sum())

print("\nDate range:")
print(df["ISO_TIME"].min(), "to", df["ISO_TIME"].max())

print("\nFirst five observations:")
print(df.head().to_string(index=False))
