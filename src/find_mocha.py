
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

file_path = BASE_DIR / "data" / "cyclone_test_2022_2025.csv"

df = pd.read_csv(file_path)

print("Searching for Cyclone Mocha...")

mocha = df[
    (df["SID"].astype(str) == "2023129N08091")
    | (df["NAME"].astype(str).str.upper() == "MOCHA")
]

if mocha.empty:
    print("Mocha not found in this dataset.")
else:
    print("\nMOCHA FOUND!")
    print("Rows:", len(mocha))
    print("SID:", mocha["SID"].unique())
    print("Dates:", mocha["ISO_TIME"].min(), "to", mocha["ISO_TIME"].max())

    print("\nAvailable columns:")
    print(mocha.columns.tolist())

    print("\nSample observations:")
    print(mocha.head(5).to_string(index=False))

    output = BASE_DIR / "data" / "mocha_historical.csv"
    mocha.to_csv(output, index=False)

    print("\nSaved to:", output)
