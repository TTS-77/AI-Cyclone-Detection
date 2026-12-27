
import pandas as pd

input_file = "data/second_cyclone_demo.csv"
output_file = "data/second_cyclone_demo_clean.csv"

df = pd.read_csv(input_file)

# Convert blank strings and invalid wind values to NaN
df["USA_WIND"] = pd.to_numeric(
    df["USA_WIND"].astype(str).str.strip(),
    errors="coerce"
)

df.to_csv(output_file, index=False)

print("Biparjoy dataset cleaned successfully!")
print("Original observations:", len(df))
print("Valid actual wind values:", df["USA_WIND"].notna().sum())
print("Missing actual wind values:", df["USA_WIND"].isna().sum())
print("Cleaned file saved:", output_file)
