import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split
)
from sklearn.pipeline import Pipeline

# Project directory
base_dir = Path(__file__).resolve().parent

# Load training dataset
train_df = pd.read_csv(
    base_dir / "dataset" / "train.csv"
)

X = train_df["text"].fillna("")
y = train_df["fraudulent"]

# Reserve validation data for threshold optimization
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Optimization Started...", flush=True)

# Create ML pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )),

    ("model", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Hyperparameter combinations
parameters = {
    "model__C": [0.1, 1, 5, 10],
    "model__class_weight": [
        "balanced",
        None,
        {0: 1, 1: 10}
    ]
}

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Grid Search
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    scoring={
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
    },
    refit="f1",
    cv=cv,
    n_jobs=2,
    verbose=2
)

# Train different combinations
grid_search.fit(X_fit, y_fit)

print("\nOptimization Completed!")

# Best parameters
print("\nBest Parameters:")
print(grid_search.best_params_)

# Best F1 Score
print("\nBest Cross Validation F1 Score:")
print(round(grid_search.best_score_ * 100, 2))

# Best model
best_model = grid_search.best_estimator_

# Display best results
results = pd.DataFrame(grid_search.cv_results_)

columns = [
    "param_model__C",
    "param_model__class_weight",
    "mean_test_precision",
    "mean_test_recall",
    "mean_test_f1"
]

print("\nTop 5 Model Configurations:")

print(
    results[columns]
    .sort_values("mean_test_f1", ascending=False)
    .head(5)
    .to_string(index=False)
)

# Save optimized pipeline
joblib.dump(
    best_model,
    base_dir / "models" / "optimized_model.pkl"
)

# Save optimization results
results[columns].to_csv(
    base_dir / "models" / "optimization_results.csv",
    index=False
)

# Save validation dataset
validation_df = pd.DataFrame({
    "text": X_val,
    "fraudulent": y_val
})

validation_df.to_csv(
    base_dir / "dataset" / "validation.csv",
    index=False
)

print("\nOptimized Model Saved Successfully!")