
from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

print("===== CYCLONE DETECTION MODEL TRAINING =====")

# Load prepared training dataset
data = pd.read_csv(
    OUTPUT_DIR / "train_detection.csv"
)

# Define features
DETECTION_FEATURES = [
    "LAT",
    "LON",
    "u10",
    "v10",
    "wind_speed",
    "t2m_C",
    "d2m_C",
    "temp_dewpoint_diff",
    "msl_hPa",
    "month_sin",
    "month_cos"
]

X_train = data[DETECTION_FEATURES]
y_train = data["cyclone_label"]

print("Training samples:", len(X_train))
print("Features:", len(DETECTION_FEATURES))

# Create model pipeline
detection_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight=None
    ))
])

# Train
print("\nTraining model...")

detection_model.fit(X_train, y_train)

print("Training completed!")

# Save model
model_path = MODEL_DIR / "final_cyclone_detection_model.joblib"

joblib.dump(detection_model, model_path)

# Save feature list
joblib.dump(
    DETECTION_FEATURES,
    MODEL_DIR / "detection_features.joblib"
)

# Feature importance
classifier = detection_model.named_steps["classifier"]

importance = pd.DataFrame({
    "Feature": DETECTION_FEATURES,
    "Importance": classifier.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))

print("\nModel saved at:", model_path)
print("\nDETECTION MODEL TRAINING COMPLETED!")
