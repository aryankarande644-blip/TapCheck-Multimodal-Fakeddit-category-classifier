"""T10 - UI redesign (ui/redesign, 2026-12-02) preserves content, behaviour and safety.

Runs the real app.py headlessly (streamlit.testing). As in T9, st.file_uploader is replaced in
memory with a function returning a real Streamlit UploadedFile; everything else is the real app.

Checks:
  a) all five sidebar sections render without exceptions; no emoji anywhere in the UI
  b) Performance section shows exactly the same tables, metrics and notices as the previous UI
     (the committed fix/critical-presentation app.py, run side by side with AppTest.from_string)
  c) the app's prediction equals a direct TapCheckPredictor call (same class, confidence, probabilities)
  d) navigation: Home -> Analyse, successful analysis -> Results, "Analyse another post" -> Analyse
  e) long text: shown clamped with a "Show full text" expander; full text kept for inference and history
  f) user text is HTML-escaped in every custom HTML block
  g) history CSV schema unchanged; all six category labels and all caveats still shown
  h) every class-wise value equals the value recomputed from cosine_fusion_confusion_matrix.csv

The only approved content change in the Performance section is the display correction of
Class 0 recall from 87.01 % to 87.00 % (18,894 / 21,716 = 87.004973 %); T10b allows exactly that cell.
"""

import csv
import io
import os
import re
import subprocess
import tempfile

import streamlit
from PIL import Image
from streamlit.testing.v1 import AppTest
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

from common import TAPCHECK_DIR, report, save_json

CURRENT = {"file": None}
streamlit.file_uploader = lambda *args, **kwargs: CURRENT["file"]

SECTIONS = ["Home", "Analyse", "Results", "Performance", "History"]
IMAGE_PATH = os.path.join("test_samples", "from_dataset", "cozywbv.jpg")
IMAGE_BYTES = open(IMAGE_PATH, "rb").read()
TEXT = "Kicked off Match.com, lifer is worried about his weight"
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")


def upload(data, name):
    return UploadedFile(UploadedFileRec(file_id=name, name=name, type="image/x", data=data), None)


def new_app():
    at = AppTest.from_file(os.path.join(TAPCHECK_DIR, "app.py"), default_timeout=300)
    return at.run()


def go(at, section):
    at.sidebar.radio[0].set_value(section).run()
    return at


def analyse(at, text, data=IMAGE_BYTES):
    CURRENT["file"] = upload(data, "ok.jpg")
    go(at, "Analyse")
    at.text_area(key="news_text").input(text)
    at.button(key="analyse_button").click().run()
    return at


def texts(at, kinds=("markdown", "caption", "info", "warning", "error", "success", "subheader",
                     "header", "title", "text")):
    out = []
    for kind in kinds:
        out += [str(e.value) for e in getattr(at, kind)]
    out += [f"{m.label} {m.value}" for m in at.metric]
    out += [e.label for e in at.expander] + [b.label for b in at.button]
    out += [str(o) for o in at.sidebar.radio[0].options] if len(at.sidebar.radio) else []
    out += [f.value.to_string() for f in at.dataframe]
    return out


def notices(at):
    return sorted(str(e.value) for kind in ("info", "warning", "success", "caption") for e in getattr(at, kind))


results = []

# a) every section renders; no emoji
at = new_app()
exceptions, emoji_hits, rendered = 0, [], []
for section in SECTIONS:
    go(at, section)
    exceptions += len(at.exception)
    rendered.append(section) if at.session_state.section == section and not at.exception else None
    emoji_hits += [t[:40] for t in texts(at) if EMOJI.search(t)]
results.append(report("T10a all five sections render without exceptions", rendered == SECTIONS and not exceptions,
                      f"rendered={rendered}; exceptions={exceptions}"))
results.append(report("T10a-2 no emoji used as icons or text in any section", not emoji_hits,
                      f"hits={emoji_hits[:5]}"))

# b) Performance content identical to the previous UI
old_source = subprocess.run(["git", "show", "fix/critical-presentation:TapCheck/app.py"], capture_output=True,
                            text=True, encoding="utf-8", check=True).stdout
# Written to a temporary UTF-8 file outside the project (from_string uses the locale encoding).
old_path = os.path.join(tempfile.mkdtemp(prefix="tapcheck_t10_"), "previous_app.py")
with open(old_path, "w", encoding="utf-8") as handle:
    handle.write(old_source)
old = AppTest.from_file(old_path, default_timeout=300).run()
new = go(new_app(), "Performance")
old_frames = [f.value for f in old.dataframe]
new_frames = [f.value for f in new.dataframe]
# The previous UI's Performance tab holds every dataframe of the old app (history was empty).
# Exactly one cell may differ: the approved display correction of Class 0 recall, 87.01 -> 87.00
# (18,894 / 21,716 = 87.004973 % in cosine_fusion_confusion_matrix.csv).
APPROVED_DIFFS = [("0 · True", "Recall", 87.01, 87.00)]
structure_equal = len(old_frames) == len(new_frames) and all(
    a.shape == b.shape and list(a.columns) == list(b.columns) and list(a.index) == list(b.index)
    for a, b in zip(old_frames, new_frames))
cell_diffs = []
if structure_equal:
    for a, b in zip(old_frames, new_frames):
        for row in a.index:
            for col in a.columns:
                if a.at[row, col] != b.at[row, col]:
                    cell_diffs.append((row, col, a.at[row, col], b.at[row, col]))
frames_equal = structure_equal and cell_diffs == APPROVED_DIFFS
old_metrics = [(m.label, m.value, m.delta) for m in old.metric]
new_metrics = [(m.label, m.value, m.delta) for m in new.metric]
missing_notices = [n for n in notices(old) if n not in "\n".join(
    "\n".join(texts(go(new_app(), s))) for s in SECTIONS)]
old_md = [m.value for m in old.markdown if str(m.value).startswith(("**How to interpret", "**Finding 1"))]
new_md = [m.value for m in new.markdown if str(m.value).startswith(("**How to interpret", "**Finding 1"))]
results.append(report("T10b Performance tables identical to the previous UI, cell by cell, except the one "
                      "approved Class 0 recall correction",
                      frames_equal, f"{len(old_frames)} old vs {len(new_frames)} new dataframes; differences={cell_diffs}"))

# h) every class-wise value in the Performance table recomputed from the official confusion matrix
with open("results/cosine_fusion_confusion_matrix.csv", encoding="utf-8") as handle:
    cm = [[int(x) for x in r[1:]] for r in list(csv.reader(handle))[1:]]
class_table = next(f for f in new_frames if "Recall" in f.columns and "Support" in f.columns)
class_mismatch = []
for i, row in enumerate(class_table.index):
    tp, support = cm[i][i], sum(cm[i])
    precision = tp / sum(cm[j][i] for j in range(6))
    recall = tp / support
    f1 = 2 * precision * recall / (precision + recall)
    expected = {"Precision": round(precision * 100, 2), "Recall": round(recall * 100, 2),
                "F1 Score": round(f1 * 100, 2), "Support": support}
    for col, value in expected.items():
        if abs(float(class_table.at[row, col]) - value) > 1e-9:
            class_mismatch.append((row, col, class_table.at[row, col], value))
results.append(report("T10h class-wise table equals values recomputed from cosine_fusion_confusion_matrix.csv",
                      not class_mismatch, f"24 values checked; mismatches={class_mismatch}"))
results.append(report("T10b-2 Performance metric cards identical (label, value, delta)",
                      old_metrics == new_metrics, f"{len(new_metrics)} metrics"))
results.append(report("T10b-3 every previous notice/caption still shown somewhere in the new UI",
                      not missing_notices, f"missing={missing_notices}"))
results.append(report("T10b-4 conclusions and interpretation text unchanged", len(old_md) == 2 and old_md == new_md,
                      f"{len(new_md)} blocks"))

# c) prediction identical to a direct predictor call
at = analyse(new_app(), TEXT)
stored = at.session_state.last_result
from model import TapCheckPredictor  # noqa: E402  (after AppTest so the cached predictor is shared)
direct = TapCheckPredictor().predict(TEXT, Image.open(io.BytesIO(IMAGE_BYTES)))
same = (stored["result"]["predicted_class"] == direct["predicted_class"]
        and abs(stored["result"]["confidence"] - direct["confidence"]) < 1e-6
        and all(abs(a - b) < 1e-6 for a, b in zip(stored["result"]["probabilities"], direct["probabilities"])))
results.append(report("T10c app prediction equals a direct TapCheckPredictor call", same,
                      f"class={direct['predicted_class']} conf={direct['confidence']:.6f}"))

# d) navigation
nav = new_app()
nav.button(key="home_start").click().run()
step1 = nav.session_state.section == "Analyse"
go(nav, "Results")
step2 = any("No analysis yet" in str(m.value) for m in nav.markdown)
analyse(nav, TEXT)
step3 = nav.session_state.section == "Results" and any(
    s.value.startswith("Analysis completed") for s in nav.success)
nav.button(key="results_again").click().run()
step4 = nav.session_state.section == "Analyse" and nav.text_area(key="news_text").value == ""
go(nav, "History")
step5 = len(nav.session_state.history) == 1 and not nav.exception
results.append(report("T10d navigation: Home CTA, empty Results state, auto-open Results, Analyse another, history kept",
                      all([step1, step2, step3, step4, step5]), f"{[step1, step2, step3, step4, step5]}"))

# e) long text
long_text = ("Breaking: " + "officials confirmed the new park schedule and volunteers reported crowds " * 40).strip()
lt = analyse(new_app(), long_text)
stored = lt.session_state.last_result
clamped = [m.value for m in lt.markdown if 'class="tc-clamp"' in str(m.value)]
full_shown = [t.value for t in lt.text]
expander_labels = [e.label for e in lt.expander]
direct_long = TapCheckPredictor().predict(long_text, Image.open(io.BytesIO(IMAGE_BYTES)))
results.append(report(
    "T10e long text clamped with 'Show full text'; full text kept for inference and history",
    bool(clamped) and "Show full text" in expander_labels and long_text in full_shown
    and stored["text"] == long_text and lt.session_state.history[0]["Text"] == long_text
    and stored["result"]["model_text"] == direct_long["model_text"]
    and abs(stored["result"]["confidence"] - direct_long["confidence"]) < 1e-6,
    f"len={len(long_text)}; expanders={expander_labels}",
))

# f) HTML escaping
evil = '<script>alert(1)</script> <b>bold</b> & "quotes"'
ev = analyse(new_app(), evil)
markdown = [str(m.value) for m in ev.markdown]
results.append(report(
    "T10f user text is HTML-escaped in custom HTML blocks",
    any("&lt;script&gt;alert(1)&lt;/script&gt;" in m for m in markdown)
    and not any("<script>alert(1)" in m for m in markdown) and not ev.exception,
))

# g) schema, labels, caveats
hist = go(ev, "History")
schema = list(hist.dataframe[0].value.columns)
all_ui = "\n".join("\n".join(texts(go(ev, s))) for s in SECTIONS)
labels = ["0 · True", "1 · Satire", "2 · Misleading", "3 · Imposter", "4 · False Connection", "5 · Manipulated"]
caveats = [
    "not reliable for content unlike those posts",
    "It is not a verdict on whether the claim is true",
    "not a calibrated probability that the prediction is correct",
    "It does not independently verify the truth of a news claim",
    "It does not measure whether the image matches the text",
    "must not be read as generalisation performance",
    "Softmax confidence is not a calibrated probability",
    "dataset categories, not fact-checking verdicts",
]
results.append(report("T10g history CSV schema unchanged",
                      schema == ["Text", "Predicted Category", "Confidence", "Decision"], f"{schema}"))
missing = [x for x in labels + caveats if x not in all_ui]
results.append(report("T10g-2 all six category labels and all caveats present", not missing, f"missing={missing}"))

save_json("t10_ui_redesign.json", {"results": results})
