
from PIL import Image
from model import TapCheckPredictor
from decision_engine import make_decision, format_prediction

print("Initializing TapCheck...")
predictor = TapCheckPredictor()

text = "A dog playing in a park on a sunny afternoon."
image = Image.open("test_samples/sample.jpg")

print("\nRunning multimodal prediction...")
result = predictor.predict(text, image)

# Pass the model output to the decision engine
decision = make_decision(
    predicted_class=result["predicted_class"],
    confidence=result["confidence"],
    probabilities=result["probabilities"],
    cosine_similarity=result["cosine_similarity"]
)

formatted = format_prediction(decision)

print("\n" + "=" * 50)
print("TAPCHECK COMPLETE ANALYSIS")
print("=" * 50)

print("Predicted category:", formatted["predicted_category"])
print("Confidence:", formatted["confidence_percent"], "%")
print("Decision:", decision["decision"])
print("Status:", formatted["status"])
print("Review required:", formatted["review_required"])
print("Message:", formatted["message"])
print("Fact checked:", formatted["is_fact_checked"])

print("\nCosine similarity:", result["cosine_similarity"])

print("\nCLASS PROBABILITIES")
for i, probability in enumerate(result["probabilities"]):
    print(f"Class {i}: {probability * 100:.2f}%")

print("\nEND-TO-END TEST COMPLETED")
