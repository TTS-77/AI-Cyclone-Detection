
import joblib
import numpy as np

model = joblib.load("models/final_wind_intensity_model.pkl")
imputer = joblib.load("models/wind_intensity_imputer.pkl")
scaler = joblib.load("models/wind_intensity_scaler.pkl")

features = [
    "LAT", "LON", "u10", "v10", "wind_speed",
    "t2m_C", "d2m_C", "temp_dewpoint_diff",
    "msl_hPa", "sst_C", "movement_speed_kmh",
    "cyclone_age_hours", "month_sin", "month_cos"
]

print("\nMODEL INFORMATION")
print("=" * 45)
print("Model type:", type(model).__name__)
print("Expected input features:", model.n_features_in_)
print("Imputer features:", imputer.n_features_in_)
print("Scaler features:", scaler.n_features_in_)

if hasattr(model, "feature_importances_"):
    importance = model.feature_importances_

    results = sorted(
        zip(features, importance),
        key=lambda x: x[1],
        reverse=True
    )

    print("\nFEATURE IMPORTANCE")
    print("=" * 45)

    for feature, score in results:
        print(f"{feature:25s}: {score:.4f}")

else:
    print("\nFeature importance is not available.")

print("\nSCALER INFORMATION")
print("=" * 45)

if hasattr(scaler, "mean_"):
    for feature, mean, scale in zip(
        features, scaler.mean_, scaler.scale_
    ):
        print(f"{feature:25s}: mean={mean:.4f}, scale={scale:.4f}")

print("\nMODEL INSPECTION COMPLETED!")
