
import pandas as pd
import numpy as np
from pathlib import Path
from intensity import estimate_intensity

datasets = {
    "Mocha": "data/mocha_historical.csv",
    "Biparjoy": "data/second_cyclone_demo_clean.csv"
}

for name, path in datasets.items():
    print("\n" + "=" * 55)
    print(f"{name.upper()} INTENSITY EVALUATION")
    print("=" * 55)

    df = pd.read_csv(path)
    df["USA_WIND"] = pd.to_numeric(df["USA_WIND"], errors="coerce")

    predictions = []

    for _, row in df.iterrows():
        # Estimate intensity using observations up to this point
        history = df[
            (df["ISO_TIME"] <= row["ISO_TIME"])
        ].copy()

        try:
            result = estimate_intensity(history)
            predictions.append(result["predicted_wind_knots"])
        except Exception as e:
            print("Prediction error:", e)
            predictions.append(np.nan)

    df["predicted_wind"] = predictions

    valid = df.dropna(subset=["USA_WIND", "predicted_wind"])

    actual = valid["USA_WIND"].astype(float)
    predicted = valid["predicted_wind"].astype(float)

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    r2 = 1 - (
        np.sum((actual - predicted) ** 2)
        / np.sum((actual - actual.mean()) ** 2)
    )

    print("Total observations:", len(df))
    print("Evaluated observations:", len(valid))
    print("MAE:", round(mae, 2), "knots")
    print("RMSE:", round(rmse, 2), "knots")
    print("R2:", round(r2, 4))

    output = f"outputs/{name.lower()}_intensity_recalculated.csv"
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv(output, index=False)

    print("Saved:", output)

print("\nINTENSITY EVALUATION COMPLETED!")
