
import pandas as pd
import requests
from PIL import Image
from io import BytesIO
from pathlib import Path
from tqdm import tqdm

DATA_PATH = "multimodal_only_samples/multimodal_test_public.tsv"
OUTPUT_DIR = Path("test_samples/100_samples")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, sep="\t")

# Select exactly 100 dataset entries before downloading
samples = df[
    (df["hasImage"] == True) &
    (df["image_url"].notna()) &
    (df["title"].notna())
].sample(n=100, random_state=42)

successful = 0
failed = 0

for _, row in tqdm(samples.iterrows(), total=100):
    try:
        response = requests.get(
            row["image_url"],
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10
        )
        response.raise_for_status()

        image = Image.open(BytesIO(response.content)).convert("RGB")
        image.save(OUTPUT_DIR / f"{row['id']}.jpg", format="JPEG")
        successful += 1

    except Exception:
        failed += 1

print("\n========== DOWNLOAD SUMMARY ==========")
print("Successful downloads:", successful)
print("Failed downloads:", failed)
print("Images saved in:", OUTPUT_DIR)
