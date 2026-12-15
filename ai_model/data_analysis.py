import pandas as pd
from pathlib import Path

# Load dataset
file_path = Path(__file__).parent / "dataset" / "fake_job_postings.csv"
df = pd.read_csv(file_path)

# Display first 5 records
print("First 5 Records:")
print(df.head())

# Dataset size
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Genuine and fake jobs count
print("\nJob Distribution:")
print(df["fraudulent"].value_counts())

# Individual counts
print("\nGenuine Jobs:", (df["fraudulent"] == 0).sum())
print("Fake Jobs:", (df["fraudulent"] == 1).sum())

# Duplicate records
print("\nDuplicate Records:", df.duplicated().sum())