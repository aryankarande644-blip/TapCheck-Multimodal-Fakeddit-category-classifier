
import torch
from pathlib import Path

checkpoint_path = Path("models/best_model.pt")

print("=" * 55)
print("TAPCHECK - CHECKPOINT INSPECTION")
print("=" * 55)

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path.resolve()}"
    )

print(f"\nCheckpoint found: {checkpoint_path.resolve()}")
print(f"File size: {checkpoint_path.stat().st_size / (1024**2):.2f} MB")

# Load checkpoint safely for a state dictionary
state_dict = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("\nCheckpoint type:", type(state_dict).__name__)
print("Total parameters/tensors:", len(state_dict))

print("\n--- MODEL LAYERS ---")

for key, value in state_dict.items():
    if torch.is_tensor(value):
        print(f"{key:55} {tuple(value.shape)}")

print("\n--- CLASSIFIER DIMENSIONS ---")

for key in state_dict:
    if key.startswith("classifier."):
        print(key, state_dict[key].shape)

print("\n--- INSPECTION COMPLETE ---")
