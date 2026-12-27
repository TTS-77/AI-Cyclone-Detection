
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

print("===== FINAL CYCLONE DETECTION TEST =====")

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model = joblib.load(
    MODEL_DIR / "final_cyclone_detection_model.joblib"
)

FEATURES = joblib.load(
    MODEL_DIR / "detection_features.joblib"
)

# ==========================================
# 3. LOAD UNSEEN TEST DATA
# ==========================================

test = pd.read_csv(
    OUTPUT_DIR / "test_detection.csv"
)

X_test = test[FEATURES]
y_test = test["cyclone_label"]

print("Test samples:", len(test))
print("Features:", len(FEATURES))

# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating test predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

# ==========================================
# 5. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)

# ==========================================
# 6. DISPLAY FINAL RESULTS
# ==========================================

print("\n===== FINAL TEST METRICS =====")

print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Cyclone", "Cyclone"],
        zero_division=0
    )
)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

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

plt.title("Cyclone Detection - Final Test Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "detection_test_confusion_matrix.png",
    dpi=300
)

plt.show()

# ==========================================
# 8. SAVE FINAL METRICS
# ==========================================

metrics = pd.DataFrame([{
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc
}])

metrics.to_csv(
    OUTPUT_DIR / "detection_test_metrics.csv",
    index=False
)

print("\nFinal metrics saved successfully!")

print("\nFINAL TEST EVALUATION COMPLETED!")
    