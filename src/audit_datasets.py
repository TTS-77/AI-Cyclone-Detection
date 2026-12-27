
import pandas as pd
from pathlib import Path

files = {
    "Mocha": "data/mocha_historical.csv",
    "Biparjoy": "data/second_cyclone_demo.csv",
    "No Cyclone": "data/no_cyclone_demo.csv"
}

for name, path in files.items():
    print("\n" + "=" * 55)
    print(f"DATASET: {name}")
    print("=" * 55)

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Column names:", list(df.columns))
    print("Duplicate rows:", df.duplicated().sum())

    print("\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() else "None")

    if "ISO_TIME" in df.columns:
        dates = pd.to_datetime(df["ISO_TIME"], errors="coerce")
        print("\nDate range:", dates.min(), "to", dates.max())
        print("Invalid dates:", dates.isna().sum())

    if "SID" in df.columns:
        print("Cyclone IDs:", df["SID"].nunique())

    if "USA_WIND" in df.columns:
        print("\nActual wind statistics:")
        print(df["USA_WIND"].describe())

    if "cyclone_label" in df.columns:
        print("\nCyclone labels:")
        print(df["cyclone_label"].value_counts(dropna=False))

print("\nDATASET AUDIT COMPLETED!")
