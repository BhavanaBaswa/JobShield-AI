import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score
)

# Project directory
base_dir = Path(__file__).resolve().parent

# Load calibrated model
model = joblib.load(
    base_dir / "models" / "calibrated_model.pkl"
)

# Load validation dataset
df = pd.read_csv(
    base_dir / "dataset" / "validation.csv"
)

X_val = df["text"].fillna("")
y_val = df["fraudulent"]

# Generate fraud probabilities
probabilities = model.predict_proba(X_val)[:, 1]

print("Threshold Optimization Started...")

results = []

# Test different thresholds
for threshold in np.arange(1, 100) / 100:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    f2 = fbeta_score(
        y_val, predictions, beta=2, zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "F2 Score": f2 * 100
    })

# Convert results into DataFrame
results_df = pd.DataFrame(results)

# Best F1 threshold
best_f1 = results_df.loc[
    results_df["F1 Score"].idxmax()
]

# Best F2 threshold
best_f2 = results_df.loc[
    results_df["F2 Score"].idxmax()
]

print("\nBest F1 Threshold:")
print(best_f1.round(2))

print("\nBest F2 Threshold:")
print(best_f2.round(2))

# Display top 10 thresholds
print("\nTop 10 Thresholds by F2 Score:")

print(
    results_df.sort_values(
        "F2 Score",
        ascending=False
    ).head(10).round(2).to_string(index=False)
)

# Save threshold results
results_df.to_csv(
    base_dir / "models" / "threshold_results.csv",
    index=False
)

# Save selected threshold
threshold_data = {
    "threshold": float(best_f2["Threshold"]),
    "selection_metric": "F2"
}

with open(
    base_dir / "models" / "threshold.json",
    "w"
) as file:
    json.dump(threshold_data, file, indent=4)

print("\nThreshold Optimization Completed!")
print("Threshold Saved Successfully!")