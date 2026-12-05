
from PIL import Image
from model import TapCheckPredictor

predictor = TapCheckPredictor()

image = Image.open("test_samples/sample.jpg").convert("RGB")

test_cases = [
    "A dog playing in a park on a sunny afternoon.",
    "The government has announced a new economic policy.",
    "A spacecraft has discovered an ocean beneath the surface of Mars.",
]

for i, text in enumerate(test_cases, 1):
    result = predictor.predict(text, image)

    print(f"\nTEST {i}")
    print("Text:", text)
    print("Predicted class:", result["predicted_class"])
    print("Confidence:", round(result["confidence"] * 100, 2), "%")
    print("Cosine similarity:", round(result["cosine_similarity"], 4))
    print("Probabilities:", [
        round(p * 100, 2) for p in result["probabilities"]
    ])
