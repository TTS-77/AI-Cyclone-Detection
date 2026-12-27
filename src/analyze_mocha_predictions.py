
from pathlib import Path
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.intensity import prepare_intensity_features
from src.detection import load_detector

print("===== CYCLONE MOCHA OBSERVATION ANALYSIS =====")

# Load Mocha dataset
df = pd.read_csv(BASE_DIR / "data" / "mocha_historical.csv")

# Prepare engineered features
prepared = prepare_intensity_features(df)

# Load detection model once
model, features = load_detector()

# Build detection input
X = prepared[features].apply(pd.to_numeric, errors="coerce")

# Predict every observation
predictions = model.predict(X)
probabilities = model.predict_proba(X)

classes = list(model.classes_)
cyclone_index = classes.index(1)

# Create results table
results = pd.DataFrame({
    "Date": prepared["ISO_TIME"],
    "Actual_Wind_knots": prepared["USA_WIND"],
    "Predicted_Result": [
        "Cyclone" if p == 1 else "No Cyclone"
        for p in predictions
    ],
    "Cyclone_Probability": probabilities[:, cyclone_index] * 100
})

print("\nOBSERVATION-BY-OBSERVATION RESULTS\n")
print(results.round(2).to_string(index=False))

# Summary
cyclone_count = int((predictions == 1).sum())
no_cyclone_count = int((predictions == 0).sum())

print("\n===== SUMMARY =====")
print("Total observations:", len(results))
print("Predicted Cyclone:", cyclone_count)
print("Predicted No Cyclone:", no_cyclone_count)

print(
    "Average cyclone probability:",
    f"{results['Cyclone_Probability'].mean():.2f}%"
)

# Save results
output = BASE_DIR / "outputs" / "mocha_detection_analysis.csv"
results.to_csv(output, index=False)

print("\nResults saved to:", output)
