
from model import TapCheckPredictor

print("=" * 50)
print("TAPCHECK MODEL LOADING TEST")
print("=" * 50)

predictor = TapCheckPredictor()

print("\nSUCCESS: Model loaded without architecture mismatch.")
print("Device:", "CPU")
print("Number of classes:", 6)
