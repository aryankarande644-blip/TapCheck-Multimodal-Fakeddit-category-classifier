
CONFIDENCE_THRESHOLD = 0.90

CLASS_NAMES = {
    0: "Class 0",
    1: "Class 1",
    2: "Class 2",
    3: "Class 3",
    4: "Class 4",
    5: "Class 5"
}


def make_decision(
    predicted_class,
    confidence,
    probabilities=None,
    cosine_similarity=None
):
    if predicted_class not in CLASS_NAMES:
        raise ValueError("Invalid predicted class")

    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")

    if probabilities is not None:
        if len(probabilities) != len(CLASS_NAMES):
            raise ValueError("Expected six class probabilities")

        if any(p < 0 or p > 1 for p in probabilities):
            raise ValueError("Invalid class probability")

    if cosine_similarity is not None:
        if not -1 <= cosine_similarity <= 1:
            raise ValueError("Invalid cosine similarity")

    if confidence >= CONFIDENCE_THRESHOLD:
        decision = "ACCEPT"
        reason = "Confidence meets the review threshold"
    else:
        decision = "NEEDS_REVIEW"
        reason = "Confidence is below the review threshold"

    return {
        "predicted_class": predicted_class,
        "class_name": CLASS_NAMES[predicted_class],
        "confidence": round(confidence * 100, 2),
        "decision": decision,
        "reason": reason,
        "cosine_similarity": cosine_similarity
    }


def format_prediction(result):
    if result["decision"] == "ACCEPT":
        status = "PREDICTION_AVAILABLE"
        message = "Prediction available. Further verification is recommended."
        review_required = False
    else:
        status = "NEEDS_REVIEW"
        message = "Prediction is uncertain. Human verification is recommended."
        review_required = True

    return {
        "predicted_category": result["class_name"],
        "confidence_percent": result["confidence"],
        "status": status,
        "review_required": review_required,
        "message": message,
        "is_fact_checked": False
    }
