
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

print("===== CYCLONE DETECTION EVALUATION =====")


# ==========================================
# 2. LOAD MODEL AND VALIDATION DATA
# ==========================================

model_path = MODEL_DIR / "final_cyclone_detection_model.joblib"

validation_path = OUTPUT_DIR / "validation_detection.csv"

model = joblib.load(model_path)

validation = pd.read_csv(validation_path)

FEATURES = joblib.load(
    MODEL_DIR / "detection_features.joblib"
)

X_val = validation[FEATURES]
y_val = validation["cyclone_label"]


# ==========================================
# 3. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating validation predictions...")

y_pred = model.predict(X_val)

y_prob = model.predict_proba(X_val)[:, 1]


# ==========================================
# 4. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(
    y_val, y_pred, zero_division=0
)

recall = recall_score(
    y_val, y_pred, zero_division=0
)

f1 = f1_score(
    y_val, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_val, y_prob)


# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

print("\n===== VALIDATION METRICS =====")

print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")


print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_val,
        y_pred,
        target_names=["No Cyclone", "Cyclone"],
        zero_division=0
    )
)


# ==========================================
# 6. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_val, y_pred)

print("\n===== CONFUSION MATRIX =====")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Cyclone", "Cyclone"],
    yticklabels=["No Cyclone", "Cyclone"]
)

plt.title("Cyclone Detection - Validation Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "detection_validation_confusion_matrix.png",
    dpi=300
)

plt.show()


# ==========================================
# 7. SAVE METRICS
# ==========================================

metrics = pd.DataFrame([{
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc
}])

metrics.to_csv(
    OUTPUT_DIR / "detection_validation_metrics.csv",
    index=False
)

print("\nMetrics saved successfully!")

print("\nVALIDATION EVALUATION COMPLETED!")
