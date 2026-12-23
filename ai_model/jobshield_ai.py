import json

if __package__:
    from .risk_score import analyze_job
    from .gemini_analysis import generate_explanation
else:
    from risk_score import analyze_job
    from gemini_analysis import generate_explanation


def analyze_job_with_ai(text):

    # Step 1: ML and rule-based analysis
    result = analyze_job(text)

    if "error" in result:
        return result

    # Step 2: Gemini explanation
    ai_result = generate_explanation(result)

    # Step 3: Combine results
    result["ai_explanation"] = ai_result["explanation"]
    result["explanation_source"] = ai_result["source"]

    return result


# Terminal testing
if __name__ == "__main__":

    while True:

        job = input("\nEnter Job Description (or exit): ")

        if job.strip().lower() == "exit":
            break

        print("\nAnalyzing Job Description...")

        result = analyze_job_with_ai(job)

        print("\n========== JOBSHIELD AI ==========")

        print(json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ))

        print("==================================")