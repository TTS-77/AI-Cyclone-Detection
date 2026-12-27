
from detection import load_detector

print("Loading cyclone detection model...")

model, features = load_detector()

print("\nMODEL LOADED SUCCESSFULLY!")
print("Model:", type(model).__name__)
print("Number of features:", len(features))
print("Features:", features)
