
import torch
from PIL import Image

from model import TapCheckPredictor, DEVICE

# Load the existing trained model
predictor = TapCheckPredictor()
model = predictor.model

text = "A dog playing in a park on a sunny afternoon."

image = Image.open(
    "test_samples/sample.jpg"
).convert("RGB")

# Prepare text
encoding = predictor.tokenizer(
    text,
    max_length=96,
    padding="max_length",
    truncation=True,
    return_tensors="pt"
)

input_ids = encoding["input_ids"].to(DEVICE)
attention_mask = encoding["attention_mask"].to(DEVICE)

# Prepare image
image_tensor = predictor.image_transform(image)
image_tensor = image_tensor.unsqueeze(0).to(DEVICE)


def run_prediction(mode):

    hooks = []

    # Disable image features for text-only experiment
    if mode == "TEXT_ONLY":
        hook = model.image_projection.register_forward_hook(
            lambda module, inputs, output: torch.zeros_like(output)
        )
        hooks.append(hook)

    # Disable text features for image-only experiment
    elif mode == "IMAGE_ONLY":
        hook = model.text_projection.register_forward_hook(
            lambda module, inputs, output: torch.zeros_like(output)
        )
        hooks.append(hook)

    try:
        with torch.inference_mode():

            logits, cosine_similarity = model(
                input_ids,
                attention_mask,
                image_tensor
            )

            probabilities = torch.softmax(logits, dim=1)

            confidence, predicted_class = torch.max(
                probabilities, dim=1
            )

        return {
            "class": int(predicted_class.item()),
            "confidence": float(confidence.item()) * 100,
            "cosine_similarity": float(cosine_similarity.item()),
            "probabilities": [
                round(float(p) * 100, 4)
                for p in probabilities[0]
            ]
        }

    finally:
        for hook in hooks:
            hook.remove()


# Run all three experiments
for mode in ["FULL_FUSION", "TEXT_ONLY", "IMAGE_ONLY"]:

    result = run_prediction(mode)

    print("\n" + "=" * 45)
    print("MODE:", mode)
    print("=" * 45)

    print("Predicted Class:", result["class"])
    print("Confidence:", round(result["confidence"], 4), "%")
    print("Cosine Similarity:", round(result["cosine_similarity"], 5))
    print("Probabilities:", result["probabilities"])
