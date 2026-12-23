import os
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Project directory
base_dir = Path(__file__).resolve().parent

# Load API key
load_dotenv(base_dir / ".env")

api_key = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client
client = genai.Client(api_key=api_key) if api_key else None


def generate_explanation(result):

    # Default explanation if Gemini is unavailable
    fallback = (
        " ".join(result.get("reasons", []))
        + " "
        + result.get("recommendation", "")
    ).strip()

    if client is None:
        return {
            "explanation": fallback,
            "source": "Rule-based fallback"
        }

    # Send only analysis results to Gemini
    analysis_data = {
        "risk_score": result["risk_score"],
        "risk_level": result["risk_level"],
        "reasons": result["reasons"],
        "recommendation": result["recommendation"]
    }

    prompt = f"""
    You are a job scam awareness assistant.

    Explain the following job risk assessment
    in simple English for college students.

    Assessment:
    {json.dumps(analysis_data)}

    Instructions:
    1. Explain why the job received this risk level.
    2. Explain the detected suspicious indicators.
    3. Provide practical safety recommendations.
    4. Do not change the risk score or risk level.
    5. Do not invent additional evidence.
    6. Do not guarantee that a job is genuine or fake.
    7. Keep the explanation within 100 words.
    8. Use plain text without markdown.
    """

    try:

        response = client.interactions.create(
            model="gemini-helium",
            input=prompt
        )

        if response.output_text:
            return {
                "explanation": response.output_text.strip(),
                "source": "Gemini AI"
            }

    except Exception as error:
        print("Gemini unavailable:", type(error).__name__)

    return {
        "explanation": fallback,
        "source": "Rule-based fallback"
    }