
import pandas as pd
from PIL import Image
from pathlib import Path

from model import TapCheckPredictor

DATA_PATH = "multimodal_only_samples/multimodal_test_public.tsv"
IMAGE_DIR = Path("test_samples/from_dataset")

df = pd.read_csv(DATA_PATH, sep="\t")

predictor = TapCheckPredictor()

sample_ids = ["cozywbv", "ctk61yw", "c0gl7r", "c0xdqy", "7o9rmx"]

samples = {}

for sample_id in sample_ids:
    row = df[df["id"] == sample_id].iloc[0]

    samples[sample_id] = {
        "text": str(row["title"]),
        "image": Image.open(
            IMAGE_DIR / f"{sample_id}.jpg"
        ).convert("RGB"),
        "actual": int(row["6_way_label"])
    }

# Fixed text: sample cozywbv
fixed_text_id = "cozywbv"
fixed_text = samples[fixed_text_id]["text"]

print("\n========== FIXED TEXT, CHANGING IMAGE ==========")

for image_id in sample_ids:

    result = predictor.predict(
        fixed_text,
        samples[image_id]["image"]
    )

    print(
        f"Text={fixed_text_id}, Image={image_id}, "
        f"Predicted={result['predicted_class']}, "
        f"Confidence={result['confidence']*100:.2f}%, "
        f"Cosine={result['cosine_similarity']:.4f}"
    )

# Fixed image: sample cozywbv
fixed_image_id = "cozywbv"
fixed_image = samples[fixed_image_id]["image"]

print("\n========== FIXED IMAGE, CHANGING TEXT ==========")

for text_id in sample_ids:

    result = predictor.predict(
        samples[text_id]["text"],
        fixed_image
    )

    print(
        f"Text={text_id}, Image={fixed_image_id}, "
        f"Predicted={result['predicted_class']}, "
        f"Confidence={result['confidence']*100:.2f}%, "
        f"Cosine={result['cosine_similarity']:.4f}"
    )
