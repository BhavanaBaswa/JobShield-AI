import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Project path
base_dir = Path(__file__).resolve().parent

# Load datasets
train_df = pd.read_csv(base_dir / "dataset" / "train.csv")
test_df = pd.read_csv(base_dir / "dataset" / "test.csv")

# Input text
X_train = train_df["text"].fillna("")
X_test = test_df["text"].fillna("")

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

# Convert text into numerical features
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Create models folder if required
model_dir = base_dir / "models"
model_dir.mkdir(exist_ok=True)

# Save vectorizer
joblib.dump(
    vectorizer,
    model_dir / "tfidf_vectorizer.pkl"
)

# Save numerical features
save_npz(
    model_dir / "X_train_tfidf.npz",
    X_train_tfidf
)

save_npz(
    model_dir / "X_test_tfidf.npz",
    X_test_tfidf
)

# Display results
print("TF-IDF Feature Extraction Successful!")

print("\nTraining Shape:", X_train_tfidf.shape)
print("Testing Shape:", X_test_tfidf.shape)

print("\nTotal Features:")
print(len(vectorizer.get_feature_names_out()))

print("\nSample Features:")
print(vectorizer.get_feature_names_out()[:20])