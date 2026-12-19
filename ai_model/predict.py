import joblib
import json
import re
from pathlib import Path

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


# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Job prediction
def predict_job(text):

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return {
            "error": "Please enter a valid job description."
        }

    # Get calibrated fraud probability
    probability = float(
        model.predict_proba([cleaned_text])[0][1]
    )

    score = round(probability * 100, 2)

    # Apply optimized threshold
    if probability >= threshold:
        prediction = "Potentially Fraudulent Job"
    else:
        prediction = "Lower Risk Job"

    # Return structured result
    return {
        "prediction": prediction,
        "ml_score": score,
        "threshold": threshold
    }


# Terminal testing
if __name__ == "__main__":

    while True:

        job = input("\nEnter Job Description (or exit): ")

        if job.strip().lower() == "exit":
            break

        result = predict_job(job)

        print("\n===== JOBSHIELD AI =====")

        if "error" in result:
            print(result["error"])

        else:
            print("Prediction:", result["prediction"])
            print("ML Fraud Score:", result["ml_score"], "/100")
            print("Decision Threshold:", result["threshold"])

        print("========================")