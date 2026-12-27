
from pathlib import Path
import pandas as pd

from detection import detect_cyclone

BASE_DIR = Path(__file__).resolve().parent.parent

# Load held-out detection test dataset
df = pd.read_csv(BASE_DIR / "outputs" / "test_detection.csv")

# Select an actual negative sample
negative = df[df["cyclone_label"] == 0].iloc[0]

features = [
    "LAT", "LON", "u10", "v10", "wind_speed",
    "t2m_C", "d2m_C", "temp_dewpoint_diff",
    "msl_hPa", "month_sin", "month_cos"
]

weather_data = {
    feature: float(negative[feature])
    for feature in features
}

result = detect_cyclone(weather_data)

print("===== NO CYCLONE TEST =====")
print("Actual label: No Cyclone")
print("Predicted result:", result["result"])
print(
    "Cyclone probability:",
    f'{result["cyclone_probability"] * 100:.2f}%'
)

if result["prediction"] == 0:
    print("\nPASS: Correctly detected no cyclone!")
else:
    print("\nMODEL PREDICTED CYCLONE: Review this sample.")
