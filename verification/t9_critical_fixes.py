"""T9 - critical presentation and error-handling fixes (2026-12-02), tested on the real app.py.

streamlit.testing cannot upload files, so st.file_uploader is replaced in memory with a
function returning a real Streamlit UploadedFile built from the given bytes. Everything
else (preview, validation, predictor, decision engine, rendering) is the real app.

Checks:
  a) invalid uploads show an error and no longer blank the Performance / History tabs
  b) a valid upload is analysed; the category name is shown; cosine is not a headline metric
  c) the Performance tab labels the validation figures NON-INDEPENDENT and shows 65.64 %
  d) the official test numbers are still displayed, recomputed from the confusion-matrix CSVs

Updated 2026-12-02 for the sidebar navigation (ui/redesign): the former Analyse / Performance /
History tabs are now sidebar sections, and a successful analysis opens the Results section.
"Tabs rendered" therefore means "every other section still renders in the same session", and
text checks read the section where the content now lives. All original checks are kept.
"""

import csv
import os

import streamlit
from streamlit.testing.v1 import AppTest
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

from common import TAPCHECK_DIR, report, save_json

CURRENT = {"file": None}
streamlit.file_uploader = lambda *args, **kwargs: CURRENT["file"]


def upload(data, name):
    return UploadedFile(UploadedFileRec(file_id=name, name=name, type="image/x", data=data), None)


SECTIONS = ["Home", "Analyse", "Results", "Performance", "History"]


def go(at, section):
    at.sidebar.radio[0].set_value(section).run()
    return at


def run_app(text, uploaded, click=True):
    CURRENT["file"] = uploaded
    at = AppTest.from_file(os.path.join(TAPCHECK_DIR, "app.py"), default_timeout=300)
    at.run()
    go(at, "Analyse")
    at.text_area(key="news_text").input(text)
    if click:
        at.button(key="analyse_button").click()
    at.run()
    return at


def all_text(at):
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "subheader", "header", "title"):
        parts += [str(e.value) for e in getattr(at, kind)]
    parts += [f"{m.label} {m.value}" for m in at.metric]
    for frame in at.dataframe:
        df = frame.value
        parts += [" ".join(map(str, df.columns)), df.to_string()]
    return "\n".join(parts)


def section_text(at, section):
    go(at, section)
    return all_text(at)


def tabs_rendered(at):
    """The other sections still render in the same session (formerly: tabs still rendered)."""
    performance = section_text(at, "Performance")
    ok_performance = "1. Overall Model Comparison" in [s.value for s in at.subheader] and not at.exception
    history = section_text(at, "History")
    ok_history = "Previous Analyses" in history and not at.exception
    return ok_performance and ok_history


results = []

# a) invalid uploads
for name, data in [("corrupted.jpg", open("test_samples/corrupted.jpg", "rb").read()),
                   ("text file renamed .png", b"this is not an image")]:
    at = run_app("A headline", upload(data, "bad.png"))
    errors = [e.value for e in at.error]
    warnings = [w.value for w in at.warning]
    no_exception = not at.exception
    no_success = not any(s.value.startswith("Analysis completed") for s in at.success)
    no_result = at.session_state.section == "Analyse" and "last_result" not in at.session_state
    rendered = tabs_rendered(at)
    results.append(report(
        f"T9a invalid upload ({name}): error shown, Performance and History sections rendered, no exception",
        any("Invalid or corrupted image" in e for e in errors) and rendered
        and no_exception and any("could not be read" in w for w in warnings)
        and no_success and no_result,
        f"errors={errors}; sections_rendered={rendered}; exceptions={len(at.exception)}",
    ))

# b) valid upload
at = run_app("Kicked off Match.com, lifer is worried about his weight",
             upload(open("test_samples/from_dataset/cozywbv.jpg", "rb").read(), "ok.jpg"))
metric_labels = [m.label for m in at.metric]
text = all_text(at)
category_metric = [m.value for m in at.metric if m.label == "Predicted Fakeddit category"]
results.append(report(
    "T9b valid upload analysed; category named; cosine not a headline metric; caveats shown",
    any(s.value.startswith("Analysis completed") for s in at.success)
    and at.session_state.section == "Results"
    and not any("osine" in label for label in metric_labels)
    and len(category_metric) == 1 and " · " in category_metric[0]
    and "not a calibrated probability" in text and "not a verdict" in text
    and len(at.expander) >= 1 and not at.exception,
    f"metrics={[(m.label, m.value) for m in at.metric][:2]}",
))
results.append(report(
    "T9b-2 sections still rendered after a successful analysis; history uses category names",
    tabs_rendered(at) and "Predicted Category" in section_text(at, "History"),
))

# Text gathered from every section of the same session, for the wording checks below.
text = "\n".join(section_text(at, s) for s in SECTIONS)

# c) validation labelling and wording
results.append(report(
    "T9c validation column labelled NON-INDEPENDENT, 65.64 % shown, 'Not reported' gone, warning present",
    "Validation subset (NON-INDEPENDENT)" in text and "65.64%" in text and "Not reported" not in text
    and "must not be read as generalisation performance" in text,
))
results.append(report(
    "T9c-2 no 'ambiguity-aware' or 'Fake News Detection' claims; out-of-distribution caveat shown",
    "mbiguity-aware" not in text and "mbiguity-Aware" not in text and "Fake News Detection" not in text
    and "not reliable for content unlike those posts" in text,
))


# d) official numbers still displayed, recomputed from the saved confusion matrices
def metrics_from_cm(path):
    rows = [[int(x) for x in r[1:]] for r in list(csv.reader(open(path)))[1:]]
    n, k = sum(map(sum, rows)), 6
    p = [rows[i][i] / sum(rows[j][i] for j in range(k)) for i in range(k)]
    r = [rows[i][i] / sum(rows[i]) for i in range(k)]
    f = [2 * a * b / (a + b) for a, b in zip(p, r)]
    s = [sum(rows[i]) for i in range(k)]
    acc = sum(rows[i][i] for i in range(k)) / n
    return [acc, sum(p) / k, sum(r) / k, sum(f) / k, sum(x * y for x, y in zip(f, s)) / n]


missing = []
for name in ("cosine_fusion", "roberta", "resnet50"):
    for value in metrics_from_cm(f"results/{name}_confusion_matrix.csv"):
        if f"{value * 100:.2f}" not in text:
            missing.append(f"{name}:{value * 100:.2f}")
for literal in ["86.41%", "79.90%", "56,047", "85.11%", "92.22%", "53.19%", "51.27%", "3,712",
                "47,704", "8,343", "4,417", "780", "84.99%", "95.77%", "58.90%", "187", "1,295"]:
    if literal not in text:
        missing.append(literal)
results.append(report("T9d official test numbers still displayed (recomputed from confusion-matrix CSVs)",
                      not missing, "all present" if not missing else f"missing: {missing}"))

save_json("t9_critical_fixes.json", {"results": results})
