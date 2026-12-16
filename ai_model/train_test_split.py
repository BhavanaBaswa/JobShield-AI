import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Dataset path
base_dir = Path(__file__).resolve().parent

# Load cleaned dataset
df = pd.read_csv(base_dir / "dataset" / "cleaned_jobs.csv")

# Input and output
X = df["text"]
y = df["fraudulent"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create training dataset
train_df = pd.DataFrame({
    "text": X_train,
    "fraudulent": y_train
})

# Create testing dataset
test_df = pd.DataFrame({
    "text": X_test,
    "fraudulent": y_test
})

# Save datasets
train_df.to_csv(
    base_dir / "dataset" / "train.csv",
    index=False
)

test_df.to_csv(
    base_dir / "dataset" / "test.csv",
    index=False
)

# Display results
print("Train-Test Split Successful!")

print("\nTraining Dataset Shape:", train_df.shape)
print("Testing Dataset Shape:", test_df.shape)

print("\nTraining Job Distribution:")
print(y_train.value_counts())

print("\nTesting Job Distribution:")
print(y_test.value_counts())

print("\nTraining Fake Percentage:")
print(round(y_train.mean() * 100, 2))

print("\nTesting Fake Percentage:")
print(round(y_test.mean() * 100, 2))