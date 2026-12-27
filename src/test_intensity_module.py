
from pathlib import Path
import pandas as pd

from intensity import estimate_intensity

BASE_DIR = Path(__file__).resolve().parent.parent

# Load actual prepared test dataset
data = pd.read_csv(BASE_DIR / "data" / "cyclone_test_2022_2025.csv")

# Select one cyclone with at least two observations
storm = data.groupby("SID").filter(lambda x: len(x) >= 2)
sid = storm["SID"].iloc[0]

observations = storm[storm["SID"] == sid].head(5).copy()

print("Testing cyclone:", sid)

try:
    result = estimate_intensity(observations)
    print("\nINTENSITY MODEL WORKING!")
    print("Predicted wind:", result["predicted_wind_knots"], "knots")
    print("Predicted wind:", result["predicted_wind_kmh"], "km/h")
except Exception as e:
    print("TEST FAILED:", e)
