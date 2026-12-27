
import os
import pandas as pd

DATA_DIR = "data"

print("===== CYCLONE PROJECT DATA CHECK =====")

files = os.listdir(DATA_DIR)

csv_files = [f for f in files if f.endswith(".csv")]

print("CSV files found:", len(csv_files))

for file in sorted(csv_files):
    path = os.path.join(DATA_DIR, file)
    df = pd.read_csv(path)

    print(f"{file}: {len(df)} rows")

print("\nDATA CHECK COMPLETED!")
