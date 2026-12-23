import re


# Suspicious patterns and their reasons
RULES = {
    "registration_fee": {
        "pattern": r"\b(?:registration|application|processing)\s+fees?\b",
        "reason": "Registration or processing fee mentioned."
    },

    "security_deposit": {
        "pattern": r"\b(?:refundable\s+)?security\s+deposit\b",
        "reason": "Security deposit mentioned."
    },

    "advance_payment": {
        "pattern": r"\b(?:advance payment|upfront payment|pay in advance)\b",
        "reason": "Advance payment mentioned."
    },

    "payment_request": {
        "pattern": r"\b(?:pay|send|transfer)\s+(?:rs\.?|inr|₹)\s*\d+",
        "reason": "Direct payment requested."
    },

    "guaranteed_job": {
        "pattern": r"\bguaranteed\s+(?:job|internship|placement|employment)\b",
        "reason": "Guaranteed employment promised."
    },

    "no_interview": {
        "pattern": r"\b(?:no interview required|without interview|no interview needed)\b",
        "reason": "Selection without an interview."
    },

    "no_qualification": {
        "pattern": r"\bno qualifications? required\b",
        "reason": "No qualifications required."
    },

    "urgency": {
        "pattern": r"\b(?:apply urgently|limited seats|pay immediately|act now|last chance)\b",
        "reason": "Urgency or pressure tactics detected."
    },

    "restricted_contact": {
        "pattern": r"\b(?:contact|apply|message)(?: us)? only (?:on|through|via) (?:whatsapp|telegram)\b",
        "reason": "Communication restricted to messaging apps."
    },

    "training_fee": {
        "pattern": r"\b(?:training fee|joining fee|interview fee)\b",
        "reason": "Training or recruitment fee mentioned."
    }
}


# Common negative statements
NEGATIVE_PATTERNS = [
    r"\b(?:we\s+)?(?:never|do not|don't)\s+"
    r"(?:charge|collect|request|require|ask for)\s+"
    r"(?:any\s+|a\s+)?"
    r"(?:(?:registration|application|processing|training)\s+fees?"
    r"|security deposit|advance payment|fees?)\b",

    r"\bno\s+(?:registration fees?|application fees?|"
    r"processing fees?|security deposit|advance payment|"
    r"training fees?)\s*(?:is required|required)?\b",

    r"\b(?:registration fees?|security deposit|advance payment)"
    r"\s+(?:is |are )?not required\b",

    r"\b(?:do not|don't|never)\s+pay\s+"
    r"(?:any\s+|a\s+)?(?:registration fees?|security deposit)\b"
]


def detect_suspicious_patterns(text):

    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()

    # Remove recognized negative statements
    for pattern in NEGATIVE_PATTERNS:
        text = re.sub(pattern, " ", text)

    detected_patterns = []
    reasons = []

    # Check suspicious patterns
    for name, rule in RULES.items():

        match = re.search(rule["pattern"], text)

        if match:
            detected_patterns.append(name)
            reasons.append(rule["reason"])

    return {
        "total_indicators": len(detected_patterns),
        "detected_patterns": detected_patterns,
        "reasons": reasons
    }


# Terminal testing
if __name__ == "__main__":

    while True:

        job = input("\nEnter Job Description (or exit): ")

        if job.strip().lower() == "exit":
            break

        if not job.strip():
            print("Please enter a job description.")
            continue

        result = detect_suspicious_patterns(job)

        print("\n===== JOBSHIELD AI =====")

        print(
            "Suspicious Indicators:",
            result["total_indicators"]
        )

        if result["reasons"]:

            print("\nReasons:")

            for reason in result["reasons"]:
                print("-", reason)

        else:
            print("No configured suspicious patterns detected.")

        print("========================")