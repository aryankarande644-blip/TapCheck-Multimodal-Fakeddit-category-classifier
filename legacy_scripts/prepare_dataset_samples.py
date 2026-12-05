
import pandas as pd
import urllib.request
from PIL import Image
from io import BytesIO
from pathlib import Path

DATA_PATH = "multimodal_only_samples/multimodal_test_public.tsv"
OUTPUT_DIR = Path("test_samples/from_dataset")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, sep="\t")

# Select samples that have images and valid URLs
samples = df[
    (df["hasImage"] == True) &
    (df["image_url"].notna()) &
    (df["title"].notna())
].head(20)

successful = 0

for _, row in samples.iterrows():

    if successful >= 5:
        break

    image_url = row["image_url"]

    try:
        request = urllib.request.Request(
            image_url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(request, timeout=15) as response:
            image_data = response.read()

        image = Image.open(BytesIO(image_data)).convert("RGB")

        filename = f"{row['id']}.jpg"
        image.save(OUTPUT_DIR / filename, format="JPEG")

        print("\nDownloaded:", filename)
        print("Title:", row["title"])
        print("Actual class:", row["6_way_label"])

        successful += 1

    except Exception as e:
        print("Could not download:", image_url)
        print("Reason:", str(e))

print(f"\nSuccessfully downloaded {successful} images.")
