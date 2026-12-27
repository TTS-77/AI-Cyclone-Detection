
import pandas as pd

files = {
    "Mocha": "data/mocha_historical.csv",
    "Biparjoy": "data/second_cyclone_demo.csv"
}

for name, path in files.items():
    df = pd.read_csv(path)

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    original = df["USA_WIND"]
    numeric = pd.to_numeric(original, errors="coerce")

    invalid = original.notna() & numeric.isna()

    print("Total observations:", len(df))
    print("Valid numeric wind values:", numeric.notna().sum())
    print("Missing wind values:", numeric.isna().sum())
    print("Unconvertible values:", invalid.sum())
    print("\nUnconvertible examples:")
    print(original[invalid].unique()[:15])

    print("\nNumeric wind statistics:")
    print(numeric.describe())

print("\nWIND DATA CHECK COMPLETED!")
