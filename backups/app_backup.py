
import streamlit as st
import pandas as pd
import plotly.express as px

from PIL import Image
from model import TapCheckPredictor
from decision_engine import make_decision, format_prediction


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TapCheck | Multimodal News Analysis",
    page_icon="🔎",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
.metric-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_predictor():
    return TapCheckPredictor()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🔎 TapCheck")
st.subheader("Multimodal Fake News Analysis System")

st.markdown(
    "Analyse news content using text and image deep learning models."
)

st.caption(
    "Powered by RoBERTa + ResNet50 + Cosine Fusion "
    "with an ambiguity-aware decision engine."
)

st.divider()


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

tab_analyse, tab_performance, tab_history = st.tabs(
    ["🔍 Analyse News", "📊 Model Performance", "📁 Analysis History"]
)


# --------------------------------------------------
# ANALYSIS TAB
# --------------------------------------------------

with tab_analyse:

    left, right = st.columns([1.2, 0.8])

    with left:
        st.subheader("Enter News Content")

        news_text = st.text_area(
            "News headline or caption",
            height=160,
            placeholder="Enter the news headline or caption here..."
        )

        uploaded_image = st.file_uploader(
            "Upload a related image",
            type=["jpg", "jpeg", "png"]
        )

    with right:
        st.subheader("Image Preview")

        if uploaded_image:
            preview = Image.open(uploaded_image).convert("RGB")
            st.image(preview, use_container_width=True)
        else:
            st.info("Your uploaded image will appear here.")

    st.divider()

    analyse_button = st.button(
        "Analyse with TapCheck",
        type="primary",
        use_container_width=True
    )

    if analyse_button:

        if not news_text.strip():
            st.warning("Please enter some news text.")

        elif uploaded_image is None:
            st.warning("Please upload an image.")

        else:
            try:
                with st.spinner(
                    "Loading models and analysing multimodal content..."
                ):
                    predictor = load_predictor()

                    image = Image.open(uploaded_image).convert("RGB")

                    result = predictor.predict(news_text, image)

                    decision = make_decision(
                        predicted_class=result["predicted_class"],
                        confidence=result["confidence"],
                        probabilities=result["probabilities"],
                        cosine_similarity=result["cosine_similarity"]
                    )

                    formatted = format_prediction(decision)

                st.success("Analysis completed successfully!")

                st.divider()
                st.subheader("Analysis Results")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Predicted Category",
                    formatted["predicted_category"]
                )

                c2.metric(
                    "Model Confidence",
                    f'{formatted["confidence_percent"]:.2f}%'
                )

                c3.metric(
                    "Cosine Similarity",
                    f'{result["cosine_similarity"]:.4f}'
                )

                if formatted["status"] == "PREDICTION_AVAILABLE":
                    st.success(
                        f'**ACCEPT — {formatted["message"]}'
                    )
                else:
                    st.warning(
                        f'**NEEDS REVIEW — {formatted["message"]}'
                    )

                st.markdown("### Class Probability Distribution")

                probability_df = pd.DataFrame({
                    "Class": [
                        f"Class {i}" for i in range(6)
                    ],
                    "Probability (%)": [
                        p * 100 for p in result["probabilities"]
                    ]
                })

                chart = px.bar(
                    probability_df,
                    x="Class",
                    y="Probability (%)",
                    color="Probability (%)",
                    color_continuous_scale="Blues",
                    text_auto=".2f"
                )

                chart.update_layout(
                    yaxis_range=[0, 100],
                    showlegend=False
                )

                st.plotly_chart(
                    chart,
                    use_container_width=True
                )

                st.markdown("### Decision Engine Assessment")

                st.write("**Status:**", formatted["status"])
                st.write(
                    "**Human review required:**",
                    "Yes" if formatted["review_required"] else "No"
                )

                st.write(
                    "**Fact checked:**",
                    "Yes" if formatted["is_fact_checked"] else "No"
                )

                st.info(
                    "TapCheck produces a machine-learning prediction. "
                    "It does not independently verify the truth of a news claim. "
                    "Human verification and reliable external sources are still necessary."
                )

                # Save analysis in session history
                if "history" not in st.session_state:
                    st.session_state.history = []

                st.session_state.history.insert(0, {
                    "Text": news_text,
                    "Predicted Class": formatted["predicted_category"],
                    "Confidence": formatted["confidence_percent"],
                    "Decision": decision["decision"]
                })

            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")


# --------------------------------------------------
# PERFORMANCE TAB
# --------------------------------------------------

with tab_performance:

    st.subheader("Independent Test Performance")

    st.write(
        "Evaluation on 56,047 samples from the Fakeddit test dataset."
    )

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

    m1.metric("Fusion Accuracy", "86.41%")
    m2.metric("Fusion Macro F1", "79.90%")
    m3.metric("Test Samples", "56,047")

    st.markdown("### Model Comparison")

    st.dataframe(
        metrics_df.set_index("Model").style.format("{:.2f}"),
        use_container_width=True
    )

    chart_df = metrics_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Macro F1", "Weighted F1"],
        var_name="Metric",
        value_name="Score"
    )

    chart = px.bar(
        chart_df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Performance Comparison"
    )

    chart.update_layout(yaxis_range=[0, 100])

    st.plotly_chart(chart, use_container_width=True)

    st.markdown("### Experimental Findings")

    st.write("""
    - Cosine Fusion achieved the highest test accuracy among the three models.
    - Fusion achieved a Macro F1 of 79.90%.
    - Fusion improved test accuracy by 4.52 percentage points over RoBERTa.
    - The model comparison uses the same 56,047 test samples.
    """)

    st.caption(
        "These are previously measured experimental results, "
        "not results generated by the current application session."
    )


# --------------------------------------------------
# HISTORY TAB
# --------------------------------------------------

with tab_history:

    st.subheader("Previous Analyses")

    history = st.session_state.get("history", [])

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Analysis History",
            data=csv,
            file_name="tapcheck_analysis_history.csv",
            mime="text/csv"
        )

    else:
        st.info(
            "No analyses yet. Run your first analysis to see it here."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "TapCheck | Academic Capstone Project | "
    "Multimodal Fake News Detection"
)
