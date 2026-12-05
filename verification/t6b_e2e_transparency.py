"""T6b - end-to-end transparency and tokenizer-input test (inference only).

Real PNG bytes -> Streamlit UploadedFile -> the exact app.py lines 139-144
(seek, Image.open, load, predictor.predict) -> prepare_image -> image transform -> model.
Spies record what each stage receives. Covers RGBA, LA and palette+tRNS PNGs.
"""

import io

import numpy as np
import torch
from PIL import Image
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

from common import report, save_json
import model as model_module
from model import TapCheckPredictor
from preprocessing import prepare_image as real_prepare

predictor = TapCheckPredictor()
log = {}


def spy_prepare(img):
    log["prepare_in_mode"] = img.mode
    log["prepare_in_alpha"] = np.array(img.convert("RGBA"))[..., 3].copy()
    return real_prepare(img)


model_module.prepare_image = spy_prepare  # predict() looks the name up in model.py

real_transform = predictor.image_transform


def spy_transform(img):
    log["transform_in_mode"] = img.mode
    log["transform_in"] = np.array(img)
    tensor = real_transform(img)
    log["tensor"] = tensor
    return tensor


predictor.image_transform = spy_transform

real_tokenizer = predictor.tokenizer


class SpyTokenizer:
    def __call__(self, *args, **kwargs):
        log["tokenizer_args"] = args
        return real_tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(real_tokenizer, name)


predictor.tokenizer = SpyTokenizer()


def make_cases():
    yy, xx = np.mgrid[0:120, 0:120]
    pixels = np.zeros((120, 120, 4), np.uint8)
    pixels[..., 0] = 220
    pixels[..., 2] = (xx * 2).astype(np.uint8)  # hidden colour under the alpha
    pixels[..., 3] = np.where(xx < 40, 0, np.where(xx < 80, 128, 255))
    rgba = Image.fromarray(pixels)
    palette = Image.new("P", (120, 120), 1)
    palette.putpalette([0, 0, 0, 200, 30, 30] + [0] * 762)
    palette.paste(0, (0, 0, 60, 120))
    palette.info["transparency"] = 0
    return {"RGBA PNG": rgba, "LA PNG": rgba.convert("LA"), "Palette+tRNS PNG": palette}


results, cases = [], {}
for name, source in make_cases().items():
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    data = buffer.getvalue()
    uploaded = UploadedFile(UploadedFileRec(file_id="t6b", name="t6b.png", type="image/png", data=data), None)
    log.clear()

    # ---- exact app.py lines 139-144 ----
    uploaded.seek(0)
    image = Image.open(uploaded)
    image.load()
    result = predictor.predict("Héllo, PsBattle world! 2024", image)

    # ---- expectations computed independently ----
    reference = Image.open(io.BytesIO(data)).convert("RGBA")
    expected = Image.alpha_composite(
        Image.new("RGBA", reference.size, (255, 255, 255, 255)), reference).convert("RGB")
    naive = Image.open(io.BytesIO(data)).convert("RGB")
    alpha = np.array(reference)[..., 3]

    checks = {
        "transparency present when reaching prepare_image": bool(log["prepare_in_alpha"].min() < 255),
        "image reaching the model transform is RGB": log["transform_in_mode"] == "RGB",
        "pixels reaching transform equal the white composite": np.array_equal(log["transform_in"], np.array(expected)),
        "fully transparent pixels became white": bool((log["transform_in"][alpha == 0] == 255).all()),
        "tensor fed to model equals transform(white composite)": torch.equal(log["tensor"], real_transform(expected)),
        "tensor differs from naive convert('RGB') path": not torch.equal(log["tensor"], real_transform(naive)),
        "tokenizer received exactly one positional arg (model_text)":
            len(log["tokenizer_args"]) == 1 and log["tokenizer_args"][0] == result["model_text"],
    }
    cases[name] = {"upload_mode": log["prepare_in_mode"], "transparent_pixels": int((alpha == 0).sum()),
                   "model_text": result["model_text"], "checks": checks}
    for check, ok in checks.items():
        results.append(report(f"T6b {name}: {check}", ok))

save_json("t6b_e2e_transparency.json", {"results": results, "cases": cases})
