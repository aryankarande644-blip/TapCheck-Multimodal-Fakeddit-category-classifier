"""T7e - Streamlit app renders without exceptions and shows the approved wording.

Uses streamlit.testing (headless). File uploads are not supported by the test
harness, so the end-to-end prediction path is covered by t3_t7_inference_checks.py
and t9_critical_fixes.py.

Updated 2026-12-02 for the sidebar navigation (ui/redesign): the three tabs became five
sidebar sections, so T7e-2/3 read the Performance section and T7e-4 checks that every
section is reachable and renders. The checks are otherwise unchanged.
"""

from streamlit.testing.v1 import AppTest

from common import report, save_json

NEW = "The 90% confidence threshold was fixed in advance and evaluated on validation and test data."
OLD = "The 90% threshold was selected using validation data"
SECTIONS = ["Home", "Analyse", "Results", "Performance", "History"]

app = AppTest.from_file("app.py", default_timeout=120).run()
exceptions = len(app.exception)

options = list(app.sidebar.radio[0].options)
rendered = []
for section in SECTIONS:
    app.sidebar.radio[0].set_value(section).run()
    exceptions += len(app.exception)
    if app.session_state.section == section and not app.exception:
        rendered.append(section)

app.sidebar.radio[0].set_value("Performance").run()
texts = [element.value for element in app.info] + [element.value for element in app.caption]

results = [
    report("T7e-1 app runs without exceptions (all sections)", exceptions == 0,
           f"{exceptions} exception(s)"),
    report("T7e-2 approved threshold wording present", any(NEW in t for t in texts)),
    report("T7e-3 unsupported wording removed", not any(OLD in t for t in texts)),
    report("T7e-4 all five sections reachable from the sidebar and rendered",
           rendered == SECTIONS and len(options) == 5,
           f"rendered: {rendered}"),
]
save_json("t7e_app_smoke.json", {"results": results})
