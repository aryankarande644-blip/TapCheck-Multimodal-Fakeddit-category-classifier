
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from model import TapCheckPredictor

DATA_PATH = "multimodal_only_samples/multimodal_test_public.tsv"
IMAGE_DIR = Path("test_samples/100_samples")
OUTPUT_PATH = "100_sample_mismatch_results.csv"

# Load dataset and match it with downloaded images
df = pd.read_csv(DATA_PATH, sep="\t")
available_ids = {p.stem for p in IMAGE_DIR.glob("*.jpg")}

df["id"] = df["id"].astype(str).str.strip()
df = df[df["id"].isin(available_ids)].copy()
df = df.drop_duplicates(subset="id").reset_index(drop=True)

# Keep only rows with valid labels and titles
df = df.dropna(subset=["title", "6_way_label"]).reset_index(drop=True)

image_paths = [IMAGE_DIR / f"{sample_id}.jpg" for sample_id in df["id"]]

# Create a shuffled image order with no image paired with its original text
rng = random.Random(42)
indices = list(range(len(df)))

while True:
    shuffled_indices = indices.copy()
    rng.shuffle(shuffled_indices)
    if all(i != shuffled_indices[i] for i in indices):
        break

print("Samples to evaluate:", len(df))
print("Loading TapCheck model...")

predictor = TapCheckPredictor()

results = []

for i in tqdm(range(len(df)), desc="Evaluating"):
    row = df.iloc[i]
    text = str(row["title"])
    true_label = int(row["6_way_label"])

    original_image = Image.open(image_paths[i]).convert("RGB")
    shuffled_image = Image.open(
        image_paths[shuffled_indices[i]]
    ).convert("RGB")

    # Original headline-image pair
    original = predictor.predict(text, original_image)

    # Same headline with a different image
    shuffled = predictor.predict(text, shuffled_image)

    results.append({
        "id": row["id"],
        "title": text,
        "true_label": true_label,
        "original_image_id": row["id"],
        "shuffled_image_id": df.iloc[shuffled_indices[i]]["id"],

        "original_prediction": original["predicted_class"],
        "original_confidence": original["confidence"],
        "original_cosine": original["cosine_similarity"],

        "shuffled_prediction": shuffled["predicted_class"],
        "shuffled_confidence": shuffled["confidence"],
        "shuffled_cosine": shuffled["cosine_similarity"],

        "original_correct": original["predicted_class"] == true_label,
        "shuffled_correct": shuffled["predicted_class"] == true_label,

        "prediction_changed": (
            original["predicted_class"] != shuffled["predicted_class"]
        )
    })

# Save individual results
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_PATH, index=False)

# Summary
print("\n========== EVALUATION RESULTS ==========")
print("Total samples:", len(results_df))

print("\n--- Original pairs ---")
print("Accuracy:", round(results_df["original_correct"].mean() * 100, 2), "%")
print("Average confidence:",
      round(results_df["original_confidence"].mean() * 100, 2), "%")
print("Review rate (<90% confidence):",
      round((results_df["original_confidence"] < 0.90).mean() * 100, 2), "%")

print("\n--- Shuffled pairs ---")
print("Accuracy:", round(results_df["shuffled_correct"].mean() * 100, 2), "%")
print("Average confidence:",
      round(results_df["shuffled_confidence"].mean() * 100, 2), "%")
print("Review rate (<90% confidence):",
      round((results_df["shuffled_confidence"] < 0.90).mean() * 100, 2), "%")

print("\n--- Pairing sensitivity ---")
print("Predictions changed:",
      results_df["prediction_changed"].sum(), "/", len(results_df))
print("Prediction change rate:",
      round(results_df["prediction_changed"].mean() * 100, 2), "%")

print("\nDetailed results saved to:", OUTPUT_PATH)
