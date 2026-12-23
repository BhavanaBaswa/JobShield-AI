import pandas as pd
import re
from pathlib import Path

# Dataset location
base_dir = Path(__file__).resolve().parent
file_path = base_dir / "dataset" / "fake_job_postings.csv"

# Load dataset
df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# Select important text columns
columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Handle missing values
df[columns] = df[columns].fillna("")

# Combine text columns
df["text"] = df[columns].agg(" ".join, axis=1)

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Apply cleaning
df["text"] = df["text"].apply(clean_text)

# Select final columns
cleaned_df = df[["text", "fraudulent"]].copy()

# Remove empty text
cleaned_df = cleaned_df[cleaned_df["text"] != ""]

# Check duplicate texts
print("Duplicate Texts:", cleaned_df["text"].duplicated().sum())

# Identify conflicting labels
conflicts = cleaned_df.groupby("text")["fraudulent"].transform("nunique") > 1

print("Conflicting Rows:", conflicts.sum())

# Exclude conflicting records
cleaned_df = cleaned_df[~conflicts]

# Remove duplicate texts
cleaned_df = cleaned_df.drop_duplicates(subset="text")

# Save cleaned dataset
output_path = base_dir / "dataset" / "cleaned_jobs.csv"

cleaned_df.to_csv(output_path, index=False)

print("\nPreprocessing Completed Successfully!")

print("\nCleaned Dataset Shape:")
print(cleaned_df.shape)

print("\nMissing Values:")
print(cleaned_df.isnull().sum())

print("\nJob Distribution:")
print(cleaned_df["fraudulent"].value_counts())

print("\nSample Cleaned Text:")
print(cleaned_df["text"].iloc[0][:500])