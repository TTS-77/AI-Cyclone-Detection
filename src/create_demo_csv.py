
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

source = BASE_DIR / "data" / "cyclone_test_2022_2025.csv"
output = BASE_DIR / "data" / "demo_cyclone.csv"

df = pd.read_csv(source)

print("Available columns:")
print(df.columns.tolist())

# Select one cyclone with at least 5 observations
storm = df.groupby("SID").filter(lambda x: len(x) >= 5)

if storm.empty:
    raise ValueError("No cyclone with at least 5 observations found.")

sid = storm["SID"].iloc[0]
demo = storm[storm["SID"] == sid].copy()

demo["ISO_TIME"] = pd.to_datetime(demo["ISO_TIME"])
demo = demo.sort_values("ISO_TIME").head(10)

demo.to_csv(output, index=False)

print("\nDemo CSV created!")
print("Cyclone SID:", sid)
print("Rows:", len(demo))
print("Saved to:", output)
