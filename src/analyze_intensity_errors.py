
import pandas as pd
import numpy as np

df = pd.read_csv("outputs/mocha_intensity_recalculated.csv")

df["USA_WIND"] = pd.to_numeric(df["USA_WIND"], errors="coerce")
df["predicted_wind"] = pd.to_numeric(
    df["predicted_wind"], errors="coerce"
)

df = df.dropna(subset=["USA_WIND", "predicted_wind"]).copy()

df["error"] = df["predicted_wind"] - df["USA_WIND"]
df["absolute_error"] = df["error"].abs()

print("\nMOCHA INTENSITY ERROR ANALYSIS")
print("=" * 45)

print("\nLargest prediction errors:")
print(
    df.nlargest(10, "absolute_error")[
        ["ISO_TIME", "USA_WIND", "predicted_wind", "error"]
    ].to_string(index=False)
)

print("\nAverage actual wind:", round(df["USA_WIND"].mean(), 2))
print("Average predicted wind:", round(df["predicted_wind"].mean(), 2))
print("Maximum actual wind:", df["USA_WIND"].max())
print("Maximum predicted wind:", round(df["predicted_wind"].max(), 2))

print("\nError analysis completed!")
