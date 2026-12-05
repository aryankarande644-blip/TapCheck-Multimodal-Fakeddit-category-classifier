"""
Inference preprocessing for TapCheck (Phase 2, 2026-12-02).

Makes application inputs match the preprocessing used in the official
independent test evaluation (TapCheck_Ambiguity_Decision_Engine.ipynb):

* Text  - the official test fed Fakeddit's ``clean_title`` column (cell 51).
          ``clean_text`` approximates that cleaning for free-form user text.
          Measured on 118,661 Fakeddit validation + test titles, it reproduces
          ``clean_title`` exactly for 94.51 % of them; the remainder differ
          because of undocumented Fakeddit rules (e.g. trailing segments after
          "|", "[x-post ...]" tags, some dates). Slang normalisation is NOT
          applied, because the official test pipeline did not apply it.
* Image - official test images were alpha-composited onto a white background
          before being converted to RGB (cell 36). ``prepare_image`` repeats
          that step; opaque images are unaffected.

No model, checkpoint or architecture is changed by this module.
"""

import re
import unicodedata

from PIL import Image

_PSBATTLE_PREFIX = re.compile(r"^\s*psbattle\s*:\s*", re.IGNORECASE)
_NON_LETTERS = re.compile(r"[^a-z\s]")
_WHITESPACE = re.compile(r"\s+")


def clean_text(text):
    """Approximate Fakeddit ``clean_title`` cleaning for one string."""
    text = _PSBATTLE_PREFIX.sub("", str(text))
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = _NON_LETTERS.sub("", text.lower())
    return _WHITESPACE.sub(" ", text).strip()


def prepare_image(image):
    """Composite any transparency onto white and return an RGB image."""
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")
