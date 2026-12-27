
from pathlib import Path

import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "final_cyclone_detection_model.joblib"
FEATURES_PATH = MODEL_DIR / "detection_features.joblib"


def load_detector():
    """Load the trained cyclone detection model and its features."""

    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)

    return model, features


def detect_cyclone(weather_data):
    """
    Predict whether cyclone conditions are detected.

    weather_data: dictionary containing the required weather features.
    """

    model, features = load_detector()

    # Arrange input in the exact training feature order
    input_data = pd.DataFrame(
        [[weather_data.get(feature) for feature in features]],
        columns=features
    )

    # Generate prediction
    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]
    classes = list(model.classes_)

    cyclone_probability = float(
        probabilities[classes.index(1)]
    )

    return {
        "prediction": prediction,
        "result": "Cyclone Detected" if prediction == 1 else "No Cyclone Detected",
        "cyclone_probability": cyclone_probability
    }
