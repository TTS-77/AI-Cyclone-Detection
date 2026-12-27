
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.intensity import prepare_intensity_features


# Model directory
MODEL_DIR = BASE_DIR / "models"

# Exact training feature order
FEATURES = [
    "LAT",
    "LON",
    "u10",
    "v10",
    "wind_speed",
    "t2m_C",
    "d2m_C",
    "temp_dewpoint_diff",
    "msl_hPa",
    "sst_C",
    "movement_speed_kmh",
    "cyclone_age_hours",
    "month_sin",
    "month_cos"
]


print("=" * 50)
print("FINAL INTENSITY MODEL EVALUATION")
print("=" * 50)

# 1. Load test dataset
print("\nLoading held-out test dataset...")

df = pd.read_csv(
    BASE_DIR / "data" / "cyclone_test_2022_2025.csv"
)

print("Original test rows:", len(df))

# 2. Convert target to numeric
df["USA_WIND"] = pd.to_numeric(
    df["USA_WIND"], errors="coerce"
)

df = df.dropna(subset=["USA_WIND"]).copy()

# 3. Prepare features separately for each cyclone
print("\nEngineering intensity features...")

prepared_groups = []

for sid, group in df.groupby("SID"):

    try:
        prepared = prepare_intensity_features(group)
        prepared_groups.append(prepared)

    except Exception as error:
        print(f"Skipping cyclone {sid}: {error}")

if not prepared_groups:
    raise ValueError("No valid cyclone observations were prepared.")

df = pd.concat(prepared_groups, ignore_index=True)

# 4. Prepare input and target
X = df[FEATURES].apply(
    pd.to_numeric, errors="coerce"
)

y_actual = pd.to_numeric(
    df["USA_WIND"], errors="coerce"
)

# Remove rows with invalid target values
valid = y_actual.notna()

X = X.loc[valid]
y_actual = y_actual.loc[valid]

print("Usable test samples:", len(X))

if len(X) == 0:
    raise ValueError("No usable test samples found.")

# 5. Load saved model and preprocessing objects
print("\nLoading trained model...")

model = joblib.load(
    MODEL_DIR / "final_wind_intensity_model.pkl"
)

imputer = joblib.load(
    MODEL_DIR / "wind_intensity_imputer.pkl"
)

scaler = joblib.load(
    MODEL_DIR / "wind_intensity_scaler.pkl"
)

print("Model loaded successfully!")

# 6. Apply original preprocessing sequence
print("\nApplying preprocessing...")

X_imputed = imputer.transform(X)

X_scaled = scaler.transform(X_imputed)

# 7. Generate predictions
print("\nGenerating intensity predictions...")

y_predicted = model.predict(X_scaled)

# 8. Calculate evaluation metrics
actual = y_actual.to_numpy(dtype=float)

mae = np.mean(
    np.abs(actual - y_predicted)
)

rmse = np.sqrt(
    np.mean((actual - y_predicted) ** 2)
)

ss_res = np.sum(
    (actual - y_predicted) ** 2
)

ss_tot = np.sum(
    (actual - np.mean(actual)) ** 2
)

r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else float("nan")

# 9. Display results
print("\n" + "=" * 50)
print("FINAL INTENSITY TEST RESULTS")
print("=" * 50)

print(f"Test samples : {len(actual)}")
print(f"MAE          : {mae:.2f} knots")
print(f"RMSE         : {rmse:.2f} knots")
print(f"R2           : {r2:.4f}")

# 10. Compare actual and predicted values
comparison = pd.DataFrame({
    "Actual Wind (knots)": actual[:10],
    "Predicted Wind (knots)": y_predicted[:10],
    "Absolute Error": np.abs(
        actual[:10] - y_predicted[:10]
    )
})

print("\nSAMPLE PREDICTIONS")
print(comparison.round(2).to_string(index=False))

# 11. Save evaluation results
output_path = BASE_DIR / "outputs" / "final_intensity_test_results.csv"

comparison_full = pd.DataFrame({
    "Actual_Wind_knots": actual,
    "Predicted_Wind_knots": y_predicted,
    "Absolute_Error": np.abs(actual - y_predicted)
})

comparison_full.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
print("\nINTENSITY EVALUATION COMPLETED!")
