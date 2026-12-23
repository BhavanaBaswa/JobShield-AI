import json
import re

# Import ML model and rule-based detection
if __package__:
    from .predict import predict_job, clean_text
    from .rule_based_detection import detect_suspicious_patterns
else:
    from predict import predict_job, clean_text
    from rule_based_detection import detect_suspicious_patterns


# Financial risk indicators
FEES = {
    "registration_fee",
    "security_deposit",
    "training_fee",
    "advance_payment"
}

# Additional suspicious indicators
PRESSURE = {
    "urgency",
    "guaranteed_job",
    "no_interview",
    "restricted_contact"
}

# Detect explicit payment requests
REQUEST = re.compile(
    r"\b(?:pay|send|transfer|submit)\b.{0,45}?\b"
    r"(?:(?:refundable |security )*deposit|"
    r"(?:registration|application|training|joining|"
    r"processing|interview) fees?|advance payment)\b"
    r"|\b(?:security deposit|registration fee|"
    r"advance payment) (?:is )?(?:required|mandatory|payable)\b"
)

# Detect negative statements
DENIAL = re.compile(
    r"\b(?:never|do not|don't|should not|must not|"
    r"not required to|no need to|avoid|no|without)\s+"
    r"(?:ever\s+)?$"
)


# Calculate combined risk score
def assess(text, ml, rules):

    findings = dict(zip(
        rules["detected_patterns"],
        rules["reasons"]
    ))

    requested = False
    direct = False

    # Check individual statements
    for part in re.split(
        r"[!?;\n]|\.(?=\s)(?!\s*\d)|\b(?:but|however)\b",
        text
    ):

        for match in REQUEST.finditer(part):

            if not DENIAL.search(part[:match.start()]):
                requested = True

        for match in re.finditer(
            r"\b(?:pay|send|transfer)\s+(?:rs\.?|inr|₹)\s*\d+",
            part
        ):

            if not DENIAL.search(part[:match.start()]):
                direct = True

    if not direct:
        findings.pop("payment_request", None)

    if requested:
        findings["fee_request"] = (
            "The message asks for a fee or deposit."
        )

    flags = set(findings)

    # Check ML prediction
    ml_flag = (
        ml["prediction"] == "Potentially Fraudulent Job"
    )

    # Minimum risk score based on rules
    floor = 0

    if flags & (FEES | PRESSURE) or ml_flag:
        floor = 40

    if requested or direct:
        floor = 85 if flags & PRESSURE else 75

    # Combine ML score and rule-based score
    score = max(float(ml["ml_score"]), floor)

    # Determine risk level
    if score >= 70:
        level = "High"

    elif score >= 40:
        level = "Medium"

    else:
        level = "Low"

    # Generate reasons
    reasons = list(findings.values())

    if ml_flag:
        reasons.append(
            f"ML score reached the review threshold "
            f"of {ml['threshold']:.0%}."
        )

    # Safety recommendations
    advice = {
        "High": (
            "Pause before applying. Do not pay. "
            "Verify through the employer's official channels."
        ),

        "Medium": (
            "Review the flagged wording and "
            "verify the recruiter independently."
        ),

        "Low": (
            "Limited suspicious signals detected. "
            "Employer identity is still unverified."
        )
    }

    # Return final result
    return {
        "risk_score": score,
        "risk_level": level,
        "ml_score": ml["ml_score"],
        "ml_threshold": ml["threshold"],
        "review_floor": floor,
        "detected_patterns": sorted(flags),
        "reasons": reasons,
        "recommendation": advice[level]
    }


# Main job analysis function
def analyze_job(text):

    if not isinstance(text, str) or not clean_text(text).strip():
        return {
            "error": "Enter a valid job description."
        }

    text = clean_text(text).replace("’", "'")

    if not re.search(r"[a-z]{2}", text):
        return {
            "error": "Please provide readable English job details."
        }

    # Get ML prediction
    ml = predict_job(text)

    if "error" in ml:
        return ml

    # Get rule-based detection results
    rules = detect_suspicious_patterns(text)

    # Combine both results
    return assess(text, ml, rules)


# Terminal testing
if __name__ == "__main__":

    while True:

        job = input("\nEnter Job Description (or exit): ")

        if job.strip().lower() == "exit":
            break

        result = analyze_job(job)

        print("\n========== JOBSHIELD AI ==========")

        print(json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ))

        print("==================================")