
import io

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image
from model import TapCheckPredictor
from decision_engine import CONFIDENCE_THRESHOLD, make_decision, format_prediction

import ui_theme as ui


# Fakeddit 6-way labels. These are dataset categories derived from the source
# subreddit, not fact-checking verdicts.
CATEGORY_NAMES = {
    0: "True", 1: "Satire", 2: "Misleading",
    3: "Imposter", 4: "False Connection", 5: "Manipulated",
}


def category_label(index):
    return f"{index} · {CATEGORY_NAMES[index]}"


# Caveat wording shared by several sections (unchanged from the previous UI).
SCOPE_CAVEAT = (
    "TapCheck was trained on Reddit posts from the Fakeddit dataset. "
    "Its categories are dataset labels, not fact-checking results, and its "
    "predictions are not reliable for content unlike those posts, "
    "even when confidence is high."
)
RESULT_CAVEAT = (
    "The category is the Fakeddit dataset label the post most "
    "resembles. It is not a verdict on whether the claim is true. "
    "Confidence is the model's softmax score for that category, "
    "not a calibrated probability that the prediction is correct."
)
DISCLAIMER = (
    "TapCheck produces a machine-learning prediction. "
    "It does not independently verify the truth of a news claim. "
    "Human verification and reliable external sources are still necessary."
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TapCheck | Multimodal Fakeddit Category Classification",
    page_icon=":material/fact_check:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ui.inject()


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_predictor():
    return TapCheckPredictor()


# --------------------------------------------------
# SESSION STATE AND NAVIGATION
# --------------------------------------------------

SECTIONS = ["Home", "Analyse", "Results", "Performance", "History"]
SECTION_LABELS = {
    "Home": ":material/home: Home",
    "Analyse": ":material/upload_file: Analyse",
    "Results": ":material/insights: Results",
    "Performance": ":material/bar_chart: Model Performance",
    "History": ":material/history: History",
}

st.session_state.setdefault("section", "Home")
st.session_state.setdefault("history", [])

# A section change requested by the previous run (e.g. after a successful analysis).
if "next_section" in st.session_state:
    st.session_state.section = st.session_state.pop("next_section")

# Keep the typed text when the user visits another section and comes back.
if "news_text" in st.session_state:
    st.session_state.news_text = st.session_state.news_text


def go_to(section):
    st.session_state.section = section


def start_new_analysis():
    st.session_state.news_text = ""
    st.session_state.section = "Analyse"


with st.sidebar:
    ui.html(
        '<div class="tc-brand"><div class="tc-brand-mark">' + ui.icon("fact_check") + "</div>"
        '<div><div class="tc-brand-name">TapCheck</div>'
        '<div class="tc-brand-sub">Multimodal Fakeddit category classifier</div></div></div>'
        '<div class="tc-nav-heading">Navigation</div>'
    )
    st.radio(
        "Navigation",
        SECTIONS,
        key="section",
        format_func=lambda s: SECTION_LABELS[s],
        label_visibility="collapsed",
    )
    ui.html(
        '<div class="tc-scope"><b>Scope.</b> Predicts one of six Fakeddit dataset categories '
        "from a headline and its image. It is not a fact-checker. "
        "RoBERTa + ResNet50, Cosine Fusion, 90% confidence review rule.</div>"
    )

section = st.session_state.section


# --------------------------------------------------
# HOME
# --------------------------------------------------

def render_home():
    ui.html(
        '<div class="tc-hero"><h1>TapCheck</h1>'
        "<p>Classify a headline and its image into one of six Fakeddit dataset "
        "categories using text and image deep learning models.</p>"
        "<p>Powered by RoBERTa + ResNet50 (Cosine Fusion architecture) "
        "with a confidence-threshold review rule.</p>"
        + ui.chip("Text + image", icon_name="join_inner")
        + ui.chip("Six dataset categories", icon_name="category")
        + ui.chip("Human review below 90% confidence", icon_name="person_check")
        + "</div>"
    )
    st.button("Start an analysis", type="primary", icon=":material/arrow_forward:",
              on_click=go_to, args=("Analyse",), key="home_start")

    ui.section_title("Results on the independent Fakeddit test set")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(ui.kpi("Fusion accuracy", "86.41%", "RoBERTa alone: 81.89%"), unsafe_allow_html=True)
    k2.markdown(ui.kpi("Fusion Macro F1", "79.90%", "RoBERTa alone: 75.15%"), unsafe_allow_html=True)
    k3.markdown(ui.kpi("Test samples", "56,047", "Fakeddit public test"), unsafe_allow_html=True)
    k4.markdown(ui.kpi("Coverage at 90%", "85.11%", "Accepted accuracy: 92.22%"), unsafe_allow_html=True)

    ui.section_title("How it works")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("Text", "The headline is cleaned as in the test evaluation and encoded by RoBERTa "
                 "fine-tuned on Fakeddit."),
        ("Image", "The image is encoded by ResNet50 (ImageNet-pretrained, fine-tuned on Fakeddit images)."),
        ("Fusion", "Both feature vectors and their cosine are combined by a classifier that "
                   "scores the six categories."),
        ("Review rule", "If the top category's confidence is below 90%, the prediction is "
                        "flagged for human review."),
    ]
    for column, (number, (title, body)) in zip((s1, s2, s3, s4), enumerate(steps, start=1)):
        column.markdown(
            f'<div class="tc-card"><div class="tc-step-num">{number}</div>'
            f'<div class="tc-card-title">{title}</div><div class="tc-card-body">{body}</div></div>',
            unsafe_allow_html=True,
        )

    ui.section_title("The six Fakeddit categories")
    left, right = st.columns(2)
    rows = [f'<div class="tc-cat"><span class="tc-cat-id">{i}</span>'
            f'<span class="tc-cat-name">{CATEGORY_NAMES[i]}</span></div>' for i in range(6)]
    left.markdown('<div class="tc-card">' + "".join(rows[:3]) + "</div>", unsafe_allow_html=True)
    right.markdown('<div class="tc-card">' + "".join(rows[3:]) + "</div>", unsafe_allow_html=True)
    st.caption(
        "Category names follow the Fakeddit 6-way labels. Each category "
        "corresponds to a fixed set of source subreddits, so these are "
        "dataset categories, not fact-checking verdicts."
    )
    st.info(SCOPE_CAVEAT, icon=":material/info:")


# --------------------------------------------------
# ANALYSE
# --------------------------------------------------

def run_analysis(news_text, uploaded_image):
    """Prediction path, unchanged from the previous UI. Returns the stored result."""
    predictor = load_predictor()

    uploaded_image.seek(0)
    image_bytes = uploaded_image.read()
    # Keep transparency; the predictor composites it onto white.
    image = Image.open(io.BytesIO(image_bytes))
    image.load()

    result = predictor.predict(news_text, image)

    decision = make_decision(
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        cosine_similarity=result["cosine_similarity"]
    )

    formatted = format_prediction(decision)

    return {
        "text": news_text,
        "image_bytes": image_bytes,
        "result": result,
        "decision": decision,
        "formatted": formatted,
    }


def render_analyse():
    ui.page_header(
        "Analyse",
        "Analyse a post",
        "Enter a headline or caption and upload its image. TapCheck predicts which "
        "Fakeddit category the post most resembles.",
    )

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        with st.container(border=True, key="card_input"):
            ui.html('<div class="tc-card-title">' + ui.icon("article") + "Headline or caption</div>")
            news_text = st.text_area(
                "News headline or caption",
                height=160,
                placeholder="Enter the news headline or caption here...",
                key="news_text",
            )
            st.caption("The text is cleaned the same way as in the official test evaluation; "
                       "only the first 96 tokens are used.")

            uploaded_image = st.file_uploader(
                "Upload a related image",
                type=["jpg", "jpeg", "png"]
            )

    with right:
        with st.container(border=True, key="card_preview"):
            ui.html('<div class="tc-card-title">' + ui.icon("image") + "Image preview</div>")

            image_valid = False

            if uploaded_image:
                try:
                    uploaded_image.seek(0)
                    preview = Image.open(uploaded_image).convert("RGB")
                    preview.load()
                    st.image(preview, use_container_width=True)
                    image_valid = True

                except Exception:
                    st.error(
                        "Invalid or corrupted image. "
                        "Please upload a valid JPG, JPEG, or PNG file.",
                        icon=":material/error:",
                    )
            else:
                ui.html('<div class="tc-preview-empty">' + ui.icon("add_photo_alternate")
                        + "Your uploaded image will appear here.</div>")

    analyse_button = st.button(
        "Analyse with TapCheck",
        type="primary",
        use_container_width=True,
        icon=":material/play_arrow:",
        key="analyse_button",
    )

    if analyse_button:

        if not news_text.strip():
            st.warning("Please enter some news text.", icon=":material/warning:")

        elif uploaded_image is None:
            st.warning("Please upload an image.", icon=":material/warning:")

        elif not image_valid:
            st.warning(
                "The uploaded image could not be read. "
                "Please upload a different image.",
                icon=":material/warning:",
            )

        else:
            try:
                with st.spinner(
                    "Loading models and analysing multimodal content..."
                ):
                    stored = run_analysis(news_text, uploaded_image)

                st.session_state.last_result = stored
                st.session_state.just_analysed = True

                # Save analysis in session history (schema unchanged)
                st.session_state.history.insert(0, {
                    "Text": news_text,
                    "Predicted Category": category_label(
                        stored["result"]["predicted_class"]
                    ),
                    "Confidence": stored["formatted"]["confidence_percent"],
                    "Decision": stored["decision"]["decision"]
                })

                st.session_state.next_section = "Results"
                st.rerun()

            except Exception as e:
                st.error(f"Analysis failed: {str(e)}", icon=":material/error:")

    st.caption(SCOPE_CAVEAT)


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

def render_results():
    stored = st.session_state.get("last_result")

    ui.page_header("Results", "Prediction results")

    if stored is None:
        ui.empty_state("insights", "No analysis yet",
                       "Analyse a headline and image to see the predicted category here.")
        st.button("Go to Analyse", type="primary", icon=":material/arrow_forward:",
                  on_click=go_to, args=("Analyse",), key="results_empty_go")
        return

    result, formatted = stored["result"], stored["formatted"]
    available = formatted["status"] == "PREDICTION_AVAILABLE"

    if st.session_state.pop("just_analysed", False):
        st.success("Analysis completed successfully!", icon=":material/check_circle:")

    c1, c2, c3 = st.columns([1.15, 1, 1])

    with c1:
        with st.container(border=True, key="card_flat_category"):
            st.metric(
                "Predicted Fakeddit category",
                category_label(result["predicted_class"])
            )
            st.caption("Fakeddit dataset category, not a fact-check verdict.")

    with c2:
        with st.container(border=True, key="card_flat_confidence"):
            st.metric(
                "Model confidence",
                f'{formatted["confidence_percent"]:.2f}%'
            )
            ui.html(ui.confidence_bar(formatted["confidence_percent"], CONFIDENCE_THRESHOLD * 100))
            st.caption(
                "Confidence of the top category. The 90% review threshold applies to this "
                "value only: below 90%, the prediction is flagged for human review."
            )

    with c3:
        with st.container(border=True, key="card_flat_decision"):
            status_chip = (ui.chip("Prediction available", "success", "check_circle") if available
                           else ui.chip("Needs human review", "warning", "person_alert"))
            ui.html('<div class="tc-decision"><div class="tc-kpi-label">Decision</div><div>'
                    + status_chip + '</div><div class="tc-card-body">'
                    + ui.escape(formatted["message"]) + "</div></div>")

    st.caption(RESULT_CAVEAT)

    chart_col, side_col = st.columns([1.4, 1], gap="large")

    with chart_col:
        with st.container(border=True, key="card_probabilities"):
            ui.html('<div class="tc-card-title">' + ui.icon("bar_chart")
                    + "Class Probability Distribution</div>")

            probability_df = pd.DataFrame({
                "Class": [
                    category_label(i) for i in range(6)
                ],
                "Probability (%)": [
                    p * 100 for p in result["probabilities"]
                ]
            }).sort_values("Probability (%)", ascending=True)

            predicted = category_label(result["predicted_class"])
            colors = [ui.COLORS["primary"] if c == predicted else ui.COLORS["border_strong"]
                      for c in probability_df["Class"]]

            chart = go.Figure(go.Bar(
                x=probability_df["Probability (%)"],
                y=probability_df["Class"],
                orientation="h",
                marker_color=colors,
                text=[f"{p:.2f}%" for p in probability_df["Probability (%)"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
            ))
            ui.style_figure(chart, height=300)
            chart.update_layout(margin=dict(l=8, r=56, t=8, b=8), showlegend=False)
            chart.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=True,
                               gridcolor=ui.COLORS["border"])
            chart.update_yaxes(showgrid=False)

            st.plotly_chart(
                chart,
                use_container_width=True
            )
            st.caption("Sorted from highest to lowest. The highlighted bar is the predicted category.")

    with side_col:
        with st.container(border=True, key="card_engine"):
            ui.html('<div class="tc-card-title">' + ui.icon("rule") + "Decision Engine Assessment</div>")

            st.write("**Status:**", formatted["status"])
            st.write(
                "**Human review required:**",
                "Yes" if formatted["review_required"] else "No"
            )

            st.write(
                "**Fact checked:**",
                "Yes" if formatted["is_fact_checked"] else "No"
            )

        if stored.get("image_bytes"):
            with st.container(border=True, key="card_thumb"):
                ui.html('<div class="tc-card-title">' + ui.icon("image") + "Analysed image</div>")
                try:
                    st.image(Image.open(io.BytesIO(stored["image_bytes"])).convert("RGB"),
                             use_container_width=True)
                except Exception:
                    st.caption("Preview unavailable.")

    with st.container(border=True, key="card_text"):
        ui.html('<div class="tc-card-title">' + ui.icon("article") + "Text</div>")
        ui.html(ui.clamped_text("Text you entered", stored["text"]))
        ui.html(ui.clamped_text(
            "Text analysed by the model (cleaned as in the official test evaluation)",
            result["model_text"], mono=True))
        with st.expander("Show full text"):
            st.markdown("**Text you entered**")
            st.text(stored["text"])
            st.markdown("**Text analysed by the model**")
            st.text(result["model_text"])

    with st.expander("Technical detail: cosine feature"):
        st.write(
            f'Cosine value: {result["cosine_similarity"]:.4f}'
        )
        st.caption(
            "This is one of the 513 inputs to the fusion classifier: "
            "the cosine between the projected text and image features. "
            "It does not measure whether the image matches the text, "
            "it is not used by the review rule, and in local tests it "
            "had no measurable effect on predictions."
        )

    st.info(DISCLAIMER, icon=":material/info:")

    st.button("Analyse another post", icon=":material/restart_alt:",
              on_click=start_new_analysis, key="results_again")


# --------------------------------------------------
# PERFORMANCE - RESEARCH DASHBOARD
# --------------------------------------------------

def render_performance():

    ui.page_header(
        "Model Performance",
        "Model Evaluation & Research Findings",
        "Independent evaluation of three deep learning models "
        "on 56,047 samples from the Fakeddit test dataset.",
        ui.chip("Independent test · 56,047 samples", "info", "verified"),
    )

    st.caption(
        "All metrics below are from our previously completed "
        "experimental evaluation."
    )

    # ==============================================
    # SECTION 1: OVERALL MODEL COMPARISON
    # ==============================================

    with st.container(border=True, key="card_perf1"):
        st.subheader("1. Overall Model Comparison")

        metrics = {
            "Model": ["RoBERTa", "ResNet50", "Cosine Fusion"],
            "Accuracy": [81.89, 71.22, 86.41],
            "Macro Precision": [81.80, 57.62, 85.30],
            "Macro Recall": [71.90, 52.04, 77.02],
            "Macro F1": [75.15, 53.52, 79.90],
            "Weighted F1": [81.43, 69.70, 86.36]
        }

        metrics_df = pd.DataFrame(metrics)

        m1, m2, m3 = st.columns(3)

        m1.metric("Fusion Accuracy", "86.41%", "+4.52 pp vs RoBERTa")
        m2.metric("Fusion Macro F1", "79.90%")
        m3.metric("Test Samples", "56,047")

        st.dataframe(
            metrics_df.set_index("Model").style.format("{:.2f}"),
            use_container_width=True
        )

        chart_df = metrics_df.melt(
            id_vars="Model",
            value_vars=[
                "Accuracy",
                "Macro Precision",
                "Macro Recall",
                "Macro F1",
                "Weighted F1"
            ],
            var_name="Metric",
            value_name="Score"
        )

        comparison_chart = px.bar(
            chart_df,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Performance Comparison Across Models",
            range_y=[0, 100],
            text_auto=".2f",
            color_discrete_sequence=ui.METRIC_COLORS,
        )
        ui.style_figure(comparison_chart, height=420)
        comparison_chart.update_traces(textposition="outside", textfont_size=10, cliponaxis=False)
        
        st.plotly_chart(
            comparison_chart,
            use_container_width=True
        )

        st.info(
            "Cosine Fusion achieved the highest overall accuracy "
            "and Macro F1 among the three evaluated models.",
            icon=":material/info:",
        )

    # ==============================================
    # SECTION 2: CONFUSION MATRIX ANALYSIS
    # ==============================================

    with st.container(border=True, key="card_perf2"):
        st.subheader("2. Confusion Matrix Analysis")

        st.write(
            "Confusion matrices show how often each model correctly "
            "classifies a class and which classes it confuses with others."
        )

        confusion_image_path = "three_model_confusion_matrices.png"

        try:
            st.image(
                confusion_image_path,
                caption="Confusion matrices: RoBERTa, ResNet50 and Cosine Fusion",
                use_container_width=True
            )
        except Exception:
            st.warning(
                "Confusion matrix image not found. "
                "Check that the PNG file is in the TapCheck project folder."
            )

        st.markdown("""
        **How to interpret these matrices:**

        - Rows represent the actual classes.
        - Columns represent the model-predicted classes.
        - Diagonal cells represent correct predictions.
        - Off-diagonal cells represent misclassifications.

        A strong diagonal indicates better classification performance.
        """)

        st.caption(
            "These are the original confusion matrices generated "
            "during the independent test evaluation. "
            "Axis numbers are the Fakeddit categories: 0 True, 1 Satire, "
            "2 Misleading, 3 Imposter, 4 False Connection, 5 Manipulated."
        )

    # ==============================================
    # SECTION 3: CLASS-WISE FUSION PERFORMANCE
    # ==============================================

    with st.container(border=True, key="card_perf3"):
        st.subheader("3. Class-wise Cosine Fusion Performance")

        st.write(
            "The following metrics show how the fusion model "
            "performed across each of the six dataset classes."
        )

        class_metrics = pd.DataFrame({
            "Class": [category_label(i) for i in range(6)],
            "Precision": [
                87.92, 73.26, 75.43, 89.12, 93.64, 92.44
            ],
            "Recall": [
                87.00, 77.41, 82.67, 47.73, 93.91, 73.41
            ],
            "F1 Score": [
                87.46, 75.28, 78.88, 62.17, 93.77, 81.83
            ],
            "Support": [
                21716, 3271, 10361, 1167, 17283, 2249
            ]
        })

        st.dataframe(
            class_metrics.set_index("Class").style.format({
                "Precision": "{:.2f}%",
                "Recall": "{:.2f}%",
                "F1 Score": "{:.2f}%"
            }),
            use_container_width=True
        )

        class_chart = class_metrics.melt(
            id_vars="Class",
            value_vars=["Precision", "Recall", "F1 Score"],
            var_name="Metric",
            value_name="Score"
        )

        class_fig = px.bar(
            class_chart,
            x="Class",
            y="Score",
            color="Metric",
            barmode="group",
            title="Class-wise Fusion Metrics",
            range_y=[0, 100],
            color_discrete_sequence=ui.METRIC_COLORS,
        )
        ui.style_figure(class_fig, height=400)
        
        st.plotly_chart(
            class_fig,
            use_container_width=True
        )

        st.warning(
            "Class 3 (Imposter) has a comparatively low recall of 47.73%. "
            "This indicates that the model misses a substantial "
            "proportion of actual Class 3 samples.",
            icon=":material/warning:",
        )

        st.caption(
            "Category names follow the Fakeddit 6-way labels. Each category "
            "corresponds to a fixed set of source subreddits, so these are "
            "dataset categories, not fact-checking verdicts."
        )

    # ==============================================
    # SECTION 4: CONFIDENCE THRESHOLD EVALUATION
    # ==============================================

    with st.container(border=True, key="card_perf4"):
        st.subheader("4. Confidence-Threshold Decision Engine Evaluation")

        st.write(
            "The decision engine uses a 90% softmax confidence "
            "threshold. Predictions below this threshold are "
            "flagged for human review."
        )

        threshold_data = pd.DataFrame({
            "Metric": [
                "Total Samples",
                "Accepted Predictions",
                "Needs Review",
                "Coverage",
                "Accuracy of Accepted Predictions",
                "Accuracy of Review Group",
                "Errors Caught",
                "Errors Remaining in Accepted Group"
            ],
            "Validation subset (NON-INDEPENDENT)": [
                "5,197",
                "4,417",
                "780",
                "84.99%",
                "95.77%",
                "65.64%",
                "58.90%",
                "187"
            ],
            "Independent Test": [
                "56,047",
                "47,704",
                "8,343",
                "85.11%",
                "92.22%",
                "53.19%",
                "51.27%",
                "3,712"
            ]
        })

        st.dataframe(
            threshold_data.style.set_properties(
                subset=["Validation subset (NON-INDEPENDENT)"],
                **{"background-color": ui.COLORS["warning_soft"], "color": ui.COLORS["text_muted"]},
            ),
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "The 5,197 validation rows come from the Fakeddit training split, on which "
            "the RoBERTa text encoder was fine-tuned. These figures are not independent "
            "and must not be read as generalisation performance. Only the Independent "
            "Test column measures performance on unseen data.",
            icon=":material/warning:",
        )

        a, b, c = st.columns(3)

        a.metric("Test Coverage", "85.11%")
        b.metric("Accepted Prediction Accuracy", "92.22%")
        c.metric("Test Errors Caught", "51.27%")

        st.info(
            "The 90% confidence threshold was fixed in advance "
            "and evaluated on validation and test data.",
            icon=":material/info:",
        )

        st.warning(
            "Softmax confidence is not a calibrated probability "
            "of correctness. Some incorrect predictions still "
            "receive confidence above 90%.",
            icon=":material/warning:",
        )

    # ==============================================
    # SECTION 5: FUSION ERROR RECOVERY ANALYSIS
    # ==============================================

    with st.container(border=True, key="card_perf5"):
        st.subheader("5. Fusion Error Recovery Analysis")

        st.write(
            "We compared predictions from Cosine Fusion against "
            "the standalone RoBERTa and ResNet50 models on identical "
            "test samples."
        )

        recovery_data = pd.DataFrame({
            "Comparison": [
                "Fusion vs RoBERTa",
                "Fusion vs ResNet50"
            ],
            "Both Correct": [43451, 37480],
            "Fusion Correct, Baseline Wrong": [4979, 10950],
            "Baseline Correct, Fusion Wrong": [2446, 2434],
            "Both Wrong": [5171, 5183]
        })

        st.dataframe(
            recovery_data.set_index("Comparison"),
            use_container_width=True
        )

        st.metric(
            "Samples Correctly Classified Only by Fusion",
            "1,295"
        )

        recovery_by_class = pd.DataFrame({
            "Class": [category_label(i) for i in range(6)],
            "Recovered Samples": [74, 143, 962, 101, 6, 9],
            "Percentage of Recoveries": [
                5.71, 11.04, 74.29, 7.80, 0.46, 0.69
            ],
            "Percentage of Class Recovered": [
                0.34, 4.37, 9.28, 8.65, 0.03, 0.40
            ]
        })

        st.markdown("#### Class-wise Fusion Recovery")

        st.dataframe(
            recovery_by_class.set_index("Class").style.format({
                "Percentage of Recoveries": "{:.2f}%",
                "Percentage of Class Recovered": "{:.2f}%"
            }),
            use_container_width=True
        )

        recovery_chart = px.bar(
            recovery_by_class,
            x="Class",
            y="Recovered Samples",
            title="Samples Correctly Recovered by Fusion "
                  "When Both Standalone Models Were Wrong",
            text="Recovered Samples",
            color_discrete_sequence=[ui.COLORS["primary"]],
        )
        ui.style_figure(recovery_chart, height=380)
        recovery_chart.update_traces(textposition="outside", cliponaxis=False)

        st.plotly_chart(
            recovery_chart,
            use_container_width=True
        )

        st.success(
            "Class 2 (Misleading) accounts for 962 of the 1,295 recovered "
            "samples (74.29%). This is a notable finding in "
            "our comparative error analysis.",
            icon=":material/check_circle:",
        )

        st.caption(
            "Recovery indicates correct predictions by Fusion "
            "where both standalone models were incorrect. "
            "It does not by itself establish why fusion succeeded."
        )

    # ==============================================
    # SECTION 6: RESEARCH CONCLUSION
    # ==============================================

    with st.container(border=True, key="card_perf6"):
        st.subheader("6. Experimental Conclusions")

        st.markdown("""
        **Finding 1 — Multimodal performance**

        Cosine Fusion achieved 86.41% test accuracy and 79.90%
        Macro F1, outperforming both standalone models on these
        overall metrics.

        **Finding 2 — Class imbalance and difficult classes**

        Class-wise results vary. Class 3 (Imposter) has substantially lower
        recall than the other classes, showing that aggregate
        accuracy alone does not describe model performance.

        **Finding 3 — Confidence-based review**

        The 90% threshold retained 85.11% test coverage and
        identified 51.27% of test errors for review. However,
        3,712 errors remained among accepted predictions.

        **Finding 4 — Complementary predictions**

        Fusion correctly classified 1,295 samples where both
        standalone models were wrong. Most of these recoveries
        occurred in Class 2 (Misleading).

        **Overall conclusion**

        The results support Cosine Fusion as the strongest
        overall model among the three evaluated configurations.
        They also highlight remaining class-specific errors
        and the limitations of confidence-only review.
        """)


# --------------------------------------------------
# HISTORY
# --------------------------------------------------

def render_history():

    history = st.session_state.get("history", [])

    chips = ""
    if history:
        review_count = sum(1 for row in history if row["Decision"] != "ACCEPT")
        chips = (ui.chip(f"{len(history)} " + ("analysis" if len(history) == 1 else "analyses"), "info", "history") + " "
                 + ui.chip(f"{review_count} needed review", "warning" if review_count else "neutral",
                           "person_alert"))

    ui.page_header("History", "Previous Analyses",
                   "Analyses from this session. History is cleared when the app is restarted.", chips)

    if history:

        history_df = pd.DataFrame(history)

        with st.container(border=True, key="card_history"):
            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Text": st.column_config.TextColumn("Text", width="large"),
                    "Confidence": st.column_config.NumberColumn("Confidence", format="%.2f%%"),
                },
            )

            csv = history_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Analysis History",
                data=csv,
                file_name="tapcheck_analysis_history.csv",
                mime="text/csv",
                icon=":material/download:",
            )

    else:
        st.info(
            "No analyses yet. Run your first analysis to see it here.",
            icon=":material/info:",
        )
        st.button("Go to Analyse", type="primary", icon=":material/arrow_forward:",
                  on_click=go_to, args=("Analyse",), key="history_empty_go")


# --------------------------------------------------
# ROUTER AND FOOTER
# --------------------------------------------------

{
    "Home": render_home,
    "Analyse": render_analyse,
    "Results": render_results,
    "Performance": render_performance,
    "History": render_history,
}[section]()

ui.html(
    '<div class="tc-footer">TapCheck | Academic Capstone Project | '
    "Multimodal Fakeddit Category Classification</div>"
)
