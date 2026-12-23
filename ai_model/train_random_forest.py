import pandas as pd
import joblib
from pathlib import Path
from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project directory
base_dir = Path(__file__).resolve().parent

# Load TF-IDF features
X_train = load_npz(
    base_dir / "models" / "X_train_tfidf.npz"
)

X_test = load_npz(
    base_dir / "models" / "X_test_tfidf.npz"
)

# Load datasets
train_df = pd.read_csv(
    base_dir / "dataset" / "train.csv"
)

test_df = pd.read_csv(
    base_dir / "dataset" / "test.csv"
)

# Target labels
y_train = train_df["fraudulent"]
y_test = test_df["fraudulent"]

print("Random Forest Training Started...")

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Predict test data
y_pred = model.predict(X_test)

# Performance metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# Display results
print("\nRANDOM FOREST PERFORMANCE")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

# Classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Genuine", "Fake"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nCorrectly Identified Genuine Jobs:", tn)
print("Genuine Jobs Predicted as Fake:", fp)
print("Fake Jobs Predicted as Genuine:", fn)
print("Correctly Identified Fake Jobs:", tp)

# Save trained model
joblib.dump(
    model,
    base_dir / "models" / "random_forest_model.pkl"
)

print("\nRandom Forest Model Saved Successfully!")