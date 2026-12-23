import pandas as pd
import joblib
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss

# Project directory
base_dir = Path(__file__).resolve().parent

# Load optimized model
model = joblib.load(
    base_dir / "models" / "optimized_model.pkl"
)

# Load training dataset
df = pd.read_csv(
    base_dir / "dataset" / "train.csv"
)

X = df["text"].fillna("")
y = df["fraudulent"]

# Recreate previous training-validation split
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Calibration Started...", flush=True)

# Original probabilities
original_probs = model.predict_proba(X_val)[:, 1]

# Probability calibration
calibrated_model = CalibratedClassifierCV(
    estimator=model,
    method="sigmoid",
    cv=5,
    n_jobs=2,
    ensemble=False
)

# Fit calibrated model
calibrated_model.fit(X_fit, y_fit)

print("Calibration Completed!")

# Calibrated probabilities
calibrated_probs = calibrated_model.predict_proba(
    X_val
)[:, 1]

# Compare probability quality
before = brier_score_loss(y_val, original_probs)
after = brier_score_loss(y_val, calibrated_probs)

print("\nCalibration Results")

print("Before Calibration:", round(before, 6))
print("After Calibration:", round(after, 6))

if after < before:
    print("Brier score improved!")
else:
    print("Brier score did not improve.")

# Save calibrated model
joblib.dump(
    calibrated_model,
    base_dir / "models" / "calibrated_model.pkl"
)

print("\nCalibrated Model Saved Successfully!")