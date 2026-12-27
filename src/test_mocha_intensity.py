
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from intensity import prepare_intensity_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

FEATURES = [
    "LAT", "LON", "u10", "v10", "wind_speed",
    "t2m_C", "d2m_C", "temp_dewpoint_diff",
    "msl_hPa", "sst_C", "movement_speed_kmh",
    "cyclone_age_hours", "month_sin", "month_cos"
]

print("===== CYCLONE MOCHA INTENSITY EVALUATION =====")

df = pd.read_csv(BASE_DIR / "data" / "mocha_historical.csv")

# Prepare chronological features
prepared = prepare_intensity_features(df)

# Load saved models
model = joblib.load(MODEL_DIR / "final_wind_intensity_model.pkl")
imputer = joblib.load(MODEL_DIR / "wind_intensity_imputer.pkl")
scaler = joblib.load(MODEL_DIR / "wind_intensity_scaler.pkl")

# Prepare input features and actual wind
X = prepared[FEATURES].apply(pd.to_numeric, errors="coerce")
actual = pd.to_numeric(prepared["USA_WIND"], errors="coerce")

valid = actual.notna()
X = X.loc[valid]
actual = actual.loc[valid]

# Apply saved preprocessing
X = imputer.transform(X)
X = scaler.transform(X)

# Predict intensity
predicted = model.predict(X)

# Calculate errors
errors = actual.to_numpy() - predicted

mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors ** 2))

print("\nTest observations:", len(actual))
print(f"MAE: {mae:.2f} knots")
print(f"RMSE: {rmse:.2f} knots")

# Compare actual and predicted values
results = pd.DataFrame({
    "Date": prepared.loc[valid, "ISO_TIME"].values,
    "Actual_Wind_knots": actual.values,
    "Predicted_Wind_knots": predicted,
    "Absolute_Error": np.abs(errors)
})

print("\nSAMPLE RESULTS:")
print(results.round(2).to_string(index=False))

# Save complete comparison
output = BASE_DIR / "outputs" / "mocha_intensity_comparison.csv"
results.to_csv(output, index=False)

print("\nSaved to:", output)
print("\nMOCHA INTENSITY EVALUATION COMPLETED!")
