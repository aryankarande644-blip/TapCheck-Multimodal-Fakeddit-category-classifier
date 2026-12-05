
import pandas as pd
from PIL import Image
from pathlib import Path

from model import TapCheckPredictor

DATA_PATH = "multimodal_only_samples/multimodal_test_public.tsv"
IMAGE_DIR = Path("test_samples/from_dataset")

df = pd.read_csv(DATA_PATH, sep="\t")

predictor = TapCheckPredictor()

# Only evaluate the five downloaded samples
sample_ids = ["cozywbv", "ctk61yw", "c0gl7r", "c0xdqy", "7o9rmx"]

results = []

for sample_id in sample_ids:

    row = df[df["id"] == sample_id].iloc[0]

    image_path = IMAGE_DIR / f"{sample_id}.jpg"

    image = Image.open(image_path).convert("RGB")
    text = str(row["title"])

    prediction = predictor.predict(text, image)

    actual = int(row["6_way_label"])
    predicted = prediction["predicted_class"]

    results.append({
        "id": sample_id,
        "actual": actual,
        "predicted": predicted,
        "correct": actual == predicted,
        "confidence": round(prediction["confidence"] * 100, 2),
        "cosine_similarity": round(
            prediction["cosine_similarity"], 4
        )
    })

    print("\n------------------------------")
    print("ID:", sample_id)
    print("Headline:", text)
    print("Actual class:", actual)
    print("Predicted class:", predicted)
    print("Correct:", actual == predicted)
    print("Confidence:", round(
        prediction["confidence"] * 100, 2
    ), "%")
    print("Cosine similarity:", round(
        prediction["cosine_similarity"], 4
    ))

result_df = pd.DataFrame(results)

print("\n========== FINAL RESULTS ==========")
print(result_df.to_string(index=False))

print(
    "\nAccuracy:",
    round(result_df["correct"].mean() * 100, 2),
    "%"
)

result_df.to_csv(
    "real_dataset_sample_results.csv",
    index=False
)

print("\nResults saved to real_dataset_sample_results.csv")
