"""T3-T7 - inference verification with the existing checkpoint (no training).

T3 golden-reference parity with the official test notebook (cell 51)
T4 app path (clean_text(title)) vs official input (clean_title) on local samples
T5 determinism
T6 transparency handling
T7 regression: strict load, empty-text guard, corrupted image, decision engine
"""

import csv
import io
import os

import numpy as np
import torch
from PIL import Image

from common import TEST_TSV, load_tsv, report, save_json, RESULTS_DIR
from decision_engine import make_decision, format_prediction
from model import TapCheckPredictor, CHECKPOINT_PATH, DEVICE
from preprocessing import clean_text, prepare_image

results = []
predictor = TapCheckPredictor()  # loads the checkpoint with strict=True
results.append(report("T7a checkpoint loads with strict=True", True, CHECKPOINT_PATH))


@torch.inference_mode()
def predict_official(text, image):
    """Replicates the official test inference (Ambiguity notebook cell 51) exactly."""
    enc = predictor.tokenizer(text, max_length=96, padding="max_length",
                              truncation=True, return_tensors="pt")
    img = predictor.image_transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    logits, cos = predictor.model(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE), img)
    probs = torch.softmax(logits, dim=1)[0]
    return {"predicted_class": int(probs.argmax()), "confidence": float(probs.max()),
            "cosine_similarity": float(cos.item())}


rows = {r["id"].strip(): r for r in load_tsv(TEST_TSV)}

# ---------------------------------------------------------------- T3
GOLDEN = {  # TapCheck_Ambiguity_Decision_Engine.ipynb, cell 51 output (official pipeline)
    "cozywbv": (4, 0.999999, 0.130596),
    "ctk61yw": (4, 1.000000, 0.125335),
    "c0gl7r": (0, 0.999863, 0.002262),
    "c0xdqy": (0, 0.990762, 0.045342),
    "7o9rmx": (1, 0.998887, 0.085976),
}
t3_rows = []
for sid, (g_cls, g_conf, g_cos) in GOLDEN.items():
    row = rows[sid]
    image = Image.open(f"test_samples/from_dataset/{sid}.jpg")
    official = predict_official(row["clean_title"], image)
    app = predictor.predict(row["title"], image)
    t3_rows.append({
        "id": sid, "true_label": int(row["6_way_label"]),
        "golden_class": g_cls, "golden_conf": g_conf, "golden_cos": g_cos,
        "official_input_class": official["predicted_class"],
        "official_input_conf": round(official["confidence"], 6),
        "official_input_cos": round(official["cosine_similarity"], 6),
        "app_class": app["predicted_class"], "app_conf": round(app["confidence"], 6),
        "app_cos": round(app["cosine_similarity"], 6), "app_model_text": app["model_text"],
    })
for r in t3_rows:
    print("   ", r["id"], "golden", r["golden_class"], r["golden_conf"], r["golden_cos"],
          "| official-input", r["official_input_class"], r["official_input_conf"], r["official_input_cos"],
          "| app", r["app_class"], r["app_conf"], r["app_cos"])
match_official = sum(r["official_input_class"] == r["golden_class"] for r in t3_rows)
match_app = sum(r["app_class"] == r["golden_class"] for r in t3_rows)
max_cos_diff = max(abs(r["official_input_cos"] - r["golden_cos"]) for r in t3_rows)
results.append(report("T3a official-input class matches notebook golden reference",
                      match_official == 5, f"{match_official}/5; max |cosine diff| {max_cos_diff:.4f}"))
results.append(report("T3b app path class matches notebook golden reference",
                      match_app == 5, f"{match_app}/5 (incl. 7o9rmx -> class 1)"))

# ---------------------------------------------------------------- T4
sample_ids = sorted(os.path.splitext(f)[0] for f in os.listdir("test_samples/100_samples"))
old_raw = {}
with open("results/100_sample_mismatch_results.csv", encoding="utf-8") as handle:
    for r in csv.DictReader(handle):
        old_raw[r["id"]] = int(r["original_prediction"])
t4_rows = []
for sid in sample_ids + list(GOLDEN):
    row = rows.get(sid)
    if row is None or not row["title"].strip():
        continue
    folder = "from_dataset" if sid in GOLDEN else "100_samples"
    image = Image.open(f"test_samples/{folder}/{sid}.jpg")
    official = predict_official(row["clean_title"], image)
    app = predictor.predict(row["title"], image)
    t4_rows.append({
        "id": sid, "true_label": int(row["6_way_label"]),
        "text_identical": clean_text(row["title"]) == row["clean_title"].strip(),
        "official_input_class": official["predicted_class"], "app_class": app["predicted_class"],
        "old_raw_text_class": old_raw.get(sid, ""),
        "official_input_conf": official["confidence"], "app_conf": app["confidence"],
    })
n = len(t4_rows)
agree = sum(r["official_input_class"] == r["app_class"] for r in t4_rows)
with_old = [r for r in t4_rows if r["old_raw_text_class"] != ""]
old_agree = sum(r["official_input_class"] == r["old_raw_text_class"] for r in with_old)
text_same = sum(r["text_identical"] for r in t4_rows)
with open(os.path.join(RESULTS_DIR, "t4_app_vs_official_input.csv"), "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(t4_rows[0]))
    writer.writeheader()
    writer.writerows(t4_rows)
results.append(report(
    "T4 app path agrees with official input (clean_title) on local samples",
    agree / n >= 0.94,
    f"new app path {agree}/{n} = {agree / n:.2%}; old raw-text path {old_agree}/{len(with_old)} = "
    f"{old_agree / len(with_old):.2%}; cleaned text identical to clean_title for {text_same}/{n}",
))
disagreements = [r for r in t4_rows if r["official_input_class"] != r["app_class"]]
for r in disagreements:
    print("    disagreement:", r["id"], "text_identical=", r["text_identical"],
          "official", r["official_input_class"], "app", r["app_class"])

# ---------------------------------------------------------------- T5
det_ok = True
for sid in ["cozywbv", "c0xdqy", "7o9rmx"]:
    image = Image.open(f"test_samples/from_dataset/{sid}.jpg")
    outs = [predictor.predict(rows[sid]["title"], image) for _ in range(5)]
    det_ok &= all(o["probabilities"] == outs[0]["probabilities"]
                  and o["cosine_similarity"] == outs[0]["cosine_similarity"] for o in outs)
results.append(report("T5 identical outputs over 5 repeated runs (3 samples)", det_ok))

# ---------------------------------------------------------------- T6
yy, xx = np.mgrid[0:96, 0:96]
rgba = np.zeros((96, 96, 4), dtype=np.uint8)
rgba[..., 0] = 200
rgba[..., 1] = (xx * 2).astype(np.uint8)
rgba[..., 3] = (yy * 2.6).clip(0, 255).astype(np.uint8)
synthetic = Image.fromarray(rgba, "RGBA")
buffer = io.BytesIO()
synthetic.save(buffer, format="PNG")
buffer.seek(0)
uploaded = Image.open(buffer)  # same as app.py: Image.open(...) without convert
uploaded.load()
manual = Image.alpha_composite(Image.new("RGBA", synthetic.size, (255, 255, 255, 255)), synthetic).convert("RGB")
same_as_manual = np.array_equal(np.array(prepare_image(uploaded)), np.array(manual))
differs_from_naive = not np.array_equal(np.array(prepare_image(uploaded)), np.array(synthetic.convert("RGB")))
opaque = Image.open("test_samples/from_dataset/cozywbv.jpg")
opaque_unchanged = np.array_equal(np.array(prepare_image(opaque)), np.array(opaque.convert("RGB")))
png_prediction = predictor.predict("a red square", uploaded)
results.append(report(
    "T6 transparency composited onto white; opaque images unchanged; PNG predicts",
    same_as_manual and differs_from_naive and opaque_unchanged,
    f"matches manual composite={same_as_manual}, differs from naive RGB={differs_from_naive}, "
    f"opaque unchanged={opaque_unchanged}, PNG class={png_prediction['predicted_class']}",
))

# ---------------------------------------------------------------- T7
image = Image.open("test_samples/from_dataset/cozywbv.jpg")
guard = []
for bad_text in ["", "   ", "2024!!!"]:
    try:
        predictor.predict(bad_text, image)
        guard.append(False)
    except ValueError:
        guard.append(True)
results.append(report("T7b empty / letter-less text rejected with ValueError", all(guard), str(guard)))

try:
    Image.open("test_samples/corrupted.jpg").convert("RGB")
    corrupted_rejected = False
except Exception:
    corrupted_rejected = True
results.append(report("T7c corrupted.jpg rejected by PIL (as in app.py)", corrupted_rejected))

engine = []
engine.append(make_decision(2, 0.95)["decision"] == "ACCEPT")
engine.append(make_decision(3, 0.65)["decision"] == "NEEDS_REVIEW")
engine.append(make_decision(0, 0.90)["decision"] == "ACCEPT")
engine.append(make_decision(0, 0.8999)["decision"] == "NEEDS_REVIEW")
engine.append(make_decision(5, 1.0)["decision"] == "ACCEPT")
engine.append(make_decision(1, 0.0)["decision"] == "NEEDS_REVIEW")
for kwargs in [dict(predicted_class=7, confidence=0.9), dict(predicted_class=1, confidence=1.5),
               dict(predicted_class=1, confidence=0.9, probabilities=[0.2] * 5),
               dict(predicted_class=1, confidence=0.9, cosine_similarity=2.0)]:
    try:
        make_decision(**kwargs)
        engine.append(False)
    except ValueError:
        engine.append(True)
engine.append(format_prediction(make_decision(2, 0.95))["status"] == "PREDICTION_AVAILABLE")
engine.append(format_prediction(make_decision(3, 0.65))["review_required"] is True)
live = predictor.predict(rows["cozywbv"]["title"], image)
live_decision = format_prediction(make_decision(live["predicted_class"], live["confidence"],
                                                live["probabilities"], live["cosine_similarity"]))
engine.append(live_decision["is_fact_checked"] is False)
results.append(report("T7d decision engine 6 functional + 4 invalid + 3 format/integration checks",
                      all(engine), f"{sum(engine)}/{len(engine)}"))

save_json("t3_t7_inference_checks.json", {"results": results, "t3_golden_parity": t3_rows,
                                          "t4_disagreements": disagreements})
