import pandas as pd
import joblib
import json

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

# Project directory
base_dir = Path(__file__).resolve().parent

# Load calibrated model
model = joblib.load(
    base_dir / "models" / "calibrated_model.pkl"
)

# Load optimized threshold
with open(
    base_dir / "models" / "threshold.json",
    "r"
) as file:
    threshold = json.load(file)["threshold"]

# Load testing dataset
test_df = pd.read_csv(
    base_dir / "dataset" / "test.csv"
)

X_test = test_df["text"].fillna("")
y_test = test_df["fraudulent"]

print("Final Model Evaluation Started...")

# Generate probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply optimized threshold
predictions = (probabilities >= threshold).astype(int)

# Calculate metrics
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

f2 = fbeta_score(
    y_test, predictions, beta=2, zero_division=0
)

roc_auc = roc_auc_score(y_test, probabilities)

average_precision = average_precision_score(
    y_test, probabilities
)

brier = brier_score_loss(y_test, probabilities)

# Display results
print("\nFINAL MODEL PERFORMANCE")

print(f"Threshold         : {threshold:.2f}")
print(f"Accuracy          : {accuracy * 100:.2f}%")
print(f"Precision         : {precision * 100:.2f}%")
print(f"Recall            : {recall * 100:.2f}%")
print(f"F1 Score          : {f1 * 100:.2f}%")
print(f"F2 Score          : {f2 * 100:.2f}%")
print(f"ROC-AUC           : {roc_auc * 100:.2f}%")
print(f"Average Precision : {average_precision * 100:.2f}%")
print(f"Brier Score       : {brier:.6f}")

# Classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Genuine", "Fake"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nCorrectly Identified Genuine Jobs:", tn)
print("Genuine Jobs Predicted as Fake:", fp)
print("Fake Jobs Predicted as Genuine:", fn)
print("Correctly Identified Fake Jobs:", tp)

print("\nFinal Evaluation Completed!")