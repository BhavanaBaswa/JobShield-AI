import joblib
import re
from pathlib import Path

base_dir = Path(__file__).resolve().parent

# Load trained model
model = joblib.load(
    base_dir / "models" / "logistic_model.pkl"
)

# Load TF-IDF vectorizer
vectorizer = joblib.load(
    base_dir / "models" / "tfidf_vectorizer.pkl"
)

# Clean input text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Prediction function
def predict_job(text):

    cleaned_text = clean_text(text)

    if not cleaned_text:
        print("Please enter a valid job description.")
        return

    features = vectorizer.transform([cleaned_text])

    if features.nnz == 0:
        print("Insufficient recognized text for prediction.")
        return

    prediction = model.predict(features)[0]

    score = model.predict_proba(features)[0][1] * 100

    print("\n===== JOBSHIELD AI =====")

    if prediction == 1:
        print("Prediction: Potentially Fraudulent Job")
    else:
        print("Prediction: Likely Genuine Job")

    print(f"ML Fraud Score: {score:.2f}/100")

    print("========================")


if __name__ == "__main__":

    while True:

        job = input("\nEnter Job Description (or exit): ")

        if job.strip().lower() == "exit":
            break

        predict_job(job)