
from PIL import Image
from model import TapCheckPredictor

IMAGE_PATH = "test_samples/from_dataset/cozywbv.jpg"
TEXT = "stargazer"

print("Loading TapCheck...")
predictor = TapCheckPredictor()

image = Image.open(IMAGE_PATH).convert("RGB")

results = []

print("\nRunning 5 repeated predictions...\n")

for i in range(5):
    result = predictor.predict(TEXT, image)
    results.append(result)

    print(f"Run {i + 1}:")
    print("Predicted class:", result["predicted_class"])
    print("Confidence:", result["confidence"])
    print("Cosine similarity:", result["cosine_similarity"])
    print()

# Check consistency
classes = [r["predicted_class"] for r in results]
confidences = [r["confidence"] for r in results]
cosines = [r["cosine_similarity"] for r in results]

print("========== CONSISTENCY REPORT ==========")
print("All predicted classes identical:", len(set(classes)) == 1)
print("All confidences identical:", len(set(confidences)) == 1)
print("All cosine similarities identical:", len(set(cosines)) == 1)

print("\nConfidence range:",
      min(confidences), "to", max(confidences))
print("Cosine similarity range:",
      min(cosines), "to", max(cosines))
