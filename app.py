import textwrap

import streamlit as st
import torch
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_MODEL = PROJECT_DIR / "final_bert_model"
MODEL_REPO = "SUITY123/newslens-ai-bert"

REPORT_PATH = PROJECT_DIR / "evaluation_results" / "classification_report.json"
MATRIX_PATH = PROJECT_DIR / "evaluation_results" / "confusion_matrix.png"

st.set_page_config(
    page_title="NewsLens-AI | Intelligence Platform",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PROFESSIONAL DESIGN
# ============================================================

st.markdown(textwrap.dedent("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5eaf3;
}

[data-testid="stHeader"] {
    background: rgba(11,17,32,0.9);
}

[data-testid="stSidebar"] {
    background: #111a2c;
    border-right: 1px solid #25334c;
}

.hero {
    padding: 28px 30px;
    border: 1px solid #263956;
    border-radius: 18px;
    background: linear-gradient(120deg,#172b49,#111a2c);
    margin-bottom: 24px;
}

.hero h1 {
    font-size: 34px;
    font-weight: 800;
    color: #f3f6ff;
    margin-bottom: 8px;
}

.hero p {
    color: #aab9d1;
    font-size: 15px;
}

.eyebrow {
    color: #68b5ff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-card {
    background: linear-gradient(135deg,#173d50,#142d43);
    border: 1px solid #28617c;
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
}

.result-label {
    color: #9ecbe6;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-value {
    font-size: 32px;
    font-weight: 800;
    color: white;
    margin-top: 8px;
}

.metric-card {
    background: #141f33;
    border: 1px solid #293a55;
    border-radius: 13px;
    padding: 18px;
}

.metric-label {
    color: #93a6c2;
    font-size: 12px;
}

.metric-value {
    color: #f1f5ff;
    font-size: 26px;
    font-weight: 800;
    margin-top: 6px;
}

.section-label {
    color: #70b9ff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg,#2563eb,#3988ed);
    border: none;
    border-radius: 9px;
    color: white;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button[kind="primary"]:hover {
    border: 1px solid #80b9ff;
    color: white;
}

div[data-testid="stForm"] {
    background: #121d30;
    border: 1px solid #293a55;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stTabs"] button {
    color: #aabbd3;
}

footer {
    visibility: hidden;
}

</style>
""").strip(), unsafe_allow_html=True)

# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Prefer the saved local model. Use Hugging Face as fallback.
    model_source = str(LOCAL_MODEL) if LOCAL_MODEL.exists() else MODEL_REPO

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source)

    model.to(device)
    model.eval()

    raw_labels = model.config.id2label

    labels = {
        int(key): value
        for key, value in raw_labels.items()
    }

    return tokenizer, model, device, labels, model_source


# ============================================================
# INFERENCE ENGINE
# ============================================================

def classify_texts(texts, tokenizer, model, device, labels):
    results = []

    clean_texts = [str(t).strip() for t in texts]

    for start in range(0, len(clean_texts), 16):
        batch = clean_texts[start:start + 16]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)

        for probability in probs.cpu().numpy():
            predicted_id = int(np.argmax(probability))
            confidence = float(probability[predicted_id])

            entropy = float(
                -np.sum(
                    probability *
                    np.log(np.clip(probability, 1e-12, 1.0))
                )
            )

            results.append({
                "category": labels[predicted_id],
                "confidence": confidence * 100,
                "entropy": entropy,
                "probabilities": {
                    labels[i]: float(probability[i] * 100)
                    for i in range(len(probability))
                }
            })

    return results


# ============================================================
# LOAD MODEL
# ============================================================

try:
    with st.spinner("Initializing BERT intelligence engine..."):
        tokenizer, model, device, labels, model_source = load_model()

    MODEL_READY = True
    MODEL_ERROR = None

except Exception as e:
    MODEL_READY = False
    MODEL_ERROR = str(e)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 📰 NewsLens-AI")
    st.caption("INTELLIGENCE PLATFORM")
    st.divider()

    st.markdown("### System status")

    if MODEL_READY:
        st.success("BERT engine operational")
        st.caption(f"Hardware: {str(device).upper()}")
    else:
        st.error("Model initialization failed")
        st.code(MODEL_ERROR)

    st.divider()

    st.markdown("### Model information")
    st.write("**Architecture:** BERT")
    st.write("**Task:** News classification")
    st.write("**Classes:** 4")
    st.write("**Max sequence:** 512 tokens")

    st.divider()

    st.markdown("### Resources")
    st.markdown(
        "[Hugging Face model ↗](https://huggingface.co/SUITY123/newslens-ai-bert)"
    )
    st.markdown(
        "[GitHub repository ↗](https://github.com/Suity234/NewsLens-AI)"
    )

    st.caption("NewsLens-AI | BERT-based NLP")


# ============================================================
# HEADER
# ============================================================

st.markdown(textwrap.dedent("""
<div class="hero">
    <div class="eyebrow">ARTIFICIAL INTELLIGENCE · NLP · DEEP LEARNING</div>
    <h1>📰 NewsLens-AI</h1>
    <p>
        Intelligent news analysis powered by a fine-tuned
        Bidirectional Encoder Representations from Transformers model.
    </p>
</div>
""").strip(), unsafe_allow_html=True)

if not MODEL_READY:
    st.error("The model could not be loaded. Check the error in the sidebar.")
    st.stop()


# ============================================================
# TOP METRICS
# ============================================================

report = {}

if REPORT_PATH.exists():
    with open(REPORT_PATH, "r") as f:
        report = json.load(f)

accuracy = report.get("accuracy", None)

if accuracy is not None:
    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("TEST ACCURACY", f"{accuracy * 100:.2f}%"),
        ("TEST SAMPLES", f"{int(report.get('macro avg', {}).get('support', 7600)):,}"),
        ("CATEGORIES", "04"),
        ("MODEL", "BERT")
    ]

    for col, (label, value) in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(textwrap.dedent(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """).strip(), unsafe_allow_html=True)

st.write("")


# ============================================================
# MAIN WORKSPACE
# ============================================================

tab_classify, tab_batch, tab_analytics, tab_about = st.tabs([
    "🔍 Article Intelligence",
    "📂 Batch Analysis",
    "📊 Model Performance",
    "ℹ️ Technical Overview"
])


# ============================================================
# TAB 1: SINGLE ARTICLE CLASSIFICATION
# ============================================================

with tab_classify:

    st.markdown("### Article Intelligence")
    st.caption("Analyze a news article using contextual Transformer representations.")

    with st.form("single_article_form"):
        article = st.text_area(
            "ARTICLE INPUT",
            height=230,
            placeholder="Paste a complete news article here...",
            help="Input is tokenized and truncated to a maximum of 512 tokens."
        )

        submitted = st.form_submit_button(
            "⚡ ANALYZE ARTICLE",
            type="primary",
            use_container_width=True
        )

    if submitted:
        if not article.strip():
            st.warning("Please enter an article first.")
        else:
            with st.spinner("Analyzing contextual representations..."):
                prediction = classify_texts(
                    [article],
                    tokenizer,
                    model,
                    device,
                    labels
                )[0]

            category = prediction["category"]
            confidence = prediction["confidence"]

            st.markdown("---")
            st.markdown("### Intelligence Report")

            left, right = st.columns([1.1, 1])

            with left:
                st.markdown(textwrap.dedent(f"""
                    <div class="result-card">
                        <div class="result-label">PREDICTED CATEGORY</div>
                        <div class="result-value">{category}</div>
                        <br>
                        <div class="result-label">MODEL CONFIDENCE</div>
                        <div class="result-value">{confidence:.2f}%</div>
                    </div>
                    """).strip(), unsafe_allow_html=True)

                st.progress(min(confidence / 100, 1.0))

                if confidence >= 85:
                    st.success("High model confidence")
                elif confidence >= 60:
                    st.warning("Moderate model confidence")
                else:
                    st.info("Low model confidence — review recommended")

            with right:
                probability_df = pd.DataFrame({
                    "Category": list(prediction["probabilities"].keys()),
                    "Probability": list(prediction["probabilities"].values())
                }).sort_values("Probability", ascending=True)

                fig = px.bar(
                    probability_df,
                    x="Probability",
                    y="Category",
                    orientation="h",
                    text=probability_df["Probability"].map(
                        lambda x: f"{x:.2f}%"
                    ),
                    color="Probability",
                    color_continuous_scale="Blues",
                    title="Category probability distribution"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0b1120",
                    plot_bgcolor="#0b1120",
                    coloraxis_showscale=False,
                    height=340,
                    margin=dict(l=5, r=5, t=55, b=5),
                    xaxis_title="Probability (%)",
                    yaxis_title=""
                )

                st.plotly_chart(fig, use_container_width=True)

            st.caption(
                f"Prediction entropy: {prediction['entropy']:.4f} | "
                f"Input length: {len(article.split())} words"
            )

            st.info(
                "Confidence represents the model's softmax probability, "
                "not a guarantee that the prediction is correct."
            )


# ============================================================
# TAB 2: BATCH CLASSIFICATION
# ============================================================

with tab_batch:

    st.markdown("### Batch Intelligence Analysis")
    st.caption("Classify multiple news articles in one inference session.")

    st.write(
        "Upload a CSV file containing an article text column. "
        "The application will generate predictions and probability scores."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV dataset",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file is not None:

        try:
            batch_df = pd.read_csv(uploaded_file)

            st.write("Dataset preview")
            st.dataframe(batch_df.head(5), use_container_width=True)

            text_columns = [
                col for col in batch_df.columns
                if batch_df[col].dtype == "object"
            ]

            if not text_columns:
                st.error("No text columns were found in the CSV.")
            else:
                text_column = st.selectbox(
                    "Select the article text column",
                    text_columns
                )

                if st.button(
                    "⚡ RUN BATCH ANALYSIS",
                    type="primary",
                    use_container_width=True
                ):

                    texts = batch_df[text_column].fillna("").astype(str).tolist()

                    valid_indices = [
                        i for i, text in enumerate(texts)
                        if text.strip()
                    ]

                    if not valid_indices:
                        st.warning("No non-empty articles were found.")
                    else:
                        valid_texts = [texts[i] for i in valid_indices]

                        progress = st.progress(0)
                        status = st.empty()
                        results = []

                        for start in range(0, len(valid_texts), 16):
                            chunk = valid_texts[start:start + 16]

                            results.extend(
                                classify_texts(
                                    chunk,
                                    tokenizer,
                                    model,
                                    device,
                                    labels
                                )
                            )

                            progress.progress(
                                min(
                                    (start + len(chunk)) / len(valid_texts),
                                    1.0
                                )
                            )

                            status.write(
                                f"Processed {len(results)} / {len(valid_texts)} articles"
                            )

                        output = batch_df.copy()

                        output["Predicted_Category"] = None
                        output["Confidence_Percent"] = np.nan
                        output["Prediction_Entropy"] = np.nan

                        for label in labels.values():
                            output[f"Probability_{label}"] = np.nan

                        for original_index, result in zip(valid_indices, results):
                            output.loc[
                                original_index, "Predicted_Category"
                            ] = result["category"]

                            output.loc[
                                original_index, "Confidence_Percent"
                            ] = result["confidence"]

                            output.loc[
                                original_index, "Prediction_Entropy"
                            ] = result["entropy"]

                            for label, value in result["probabilities"].items():
                                output.loc[
                                    original_index, f"Probability_{label}"
                                ] = value

                        st.session_state["batch_output"] = output

                        status.success(
                            f"Successfully classified {len(results)} articles."
                        )

        except Exception as e:
            st.error(f"CSV processing error: {e}")

    if "batch_output" in st.session_state:
        output = st.session_state["batch_output"]

        st.markdown("#### Batch results")
        st.dataframe(output, use_container_width=True)

        st.download_button(
            "⬇ Download classification report (CSV)",
            data=output.to_csv(index=False).encode("utf-8"),
            file_name="newslens_batch_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================

with tab_analytics:

    st.markdown("### Model Evaluation & Performance")
    st.caption("Results calculated from the saved unseen test-set evaluation.")

    if report:

        class_names = [
            name for name in labels.values()
            if name in report
        ]

        performance_data = []

        for name in class_names:
            values = report[name]

            performance_data.append({
                "Category": name,
                "Precision": values["precision"] * 100,
                "Recall": values["recall"] * 100,
                "F1-score": values["f1-score"] * 100,
                "Support": int(values["support"])
            })

        performance_df = pd.DataFrame(performance_data)

        fig = go.Figure()

        for metric in ["Precision", "Recall", "F1-score"]:
            fig.add_trace(
                go.Bar(
                    name=metric,
                    x=performance_df["Category"],
                    y=performance_df[metric],
                    text=performance_df[metric].map(
                        lambda x: f"{x:.2f}%"
                    ),
                    textposition="auto"
                )
            )

        fig.update_layout(
            title="Per-category evaluation metrics",
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            yaxis_title="Score (%)",
            yaxis=dict(range=[0, 105]),
            height=440,
            legend_title="Metric"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Detailed evaluation report")

        display_df = performance_df.copy()

        for metric in ["Precision", "Recall", "F1-score"]:
            display_df[metric] = display_df[metric].map(
                lambda x: f"{x:.2f}%"
            )

        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True
        )

        st.markdown("#### Confusion matrix")

        if MATRIX_PATH.exists():
            st.image(
                str(MATRIX_PATH),
                caption="BERT classification confusion matrix",
                use_container_width=True
            )
        else:
            st.warning("Confusion matrix image was not found.")

        macro = report.get("macro avg", {})

        a, b, c = st.columns(3)

        a.metric("Macro Precision", f"{macro.get('precision', 0)*100:.2f}%")
        b.metric("Macro Recall", f"{macro.get('recall', 0)*100:.2f}%")
        c.metric("Macro F1-score", f"{macro.get('f1-score', 0)*100:.2f}%")

        st.caption(
            "These metrics come from the saved test evaluation, "
            "not from the articles entered in the application."
        )

    else:
        st.warning("Evaluation report is missing.")


# ============================================================
# TAB 4: TECHNICAL OVERVIEW
# ============================================================

with tab_about:

    st.markdown("### Technical Architecture")

    st.write(
        "NewsLens-AI is a Transformer-based NLP application "
        "that performs multi-class news classification."
    )

    st.markdown("#### Processing pipeline")

    pipeline = [
        "01 · User article input",
        "02 · BERT tokenizer",
        "03 · Contextual Transformer encoding",
        "04 · Classification head",
        "05 · Softmax probability calculation",
        "06 · Predicted news category"
    ]

    for step in pipeline:
        st.markdown(textwrap.dedent(f"""
            <div style="
                background:#14243b;
                border:1px solid #2c4566;
                border-radius:9px;
                padding:13px 17px;
                margin:8px 0;
                color:#dce9fb;
                font-weight:600;
            ">{step}</div>
            """).strip(), unsafe_allow_html=True)

    st.markdown("#### Supported categories")

    cols = st.columns(4)

    for col, category in zip(
        cols,
        ["World", "Sports", "Business", "Sci/Tech"]
    ):
        with col:
            st.markdown(textwrap.dedent(f"""
                <div class="metric-card" style="text-align:center;">
                    <div class="metric-value" style="font-size:18px;">
                        {category}
                    </div>
                </div>
                """).strip(), unsafe_allow_html=True)

    st.markdown("#### Model specifications")

    st.write({
        "Architecture": "BERT",
        "Task": "Four-class sequence classification",
        "Maximum input length": 512,
        "Inference framework": "PyTorch",
        "Tokenizer": "Hugging Face Transformers",
        "Interface": "Streamlit",
        "Hardware": str(device),
        "Model source": model_source
    })

    st.markdown("#### External resources")

    st.markdown(
        "[View trained model on Hugging Face](https://huggingface.co/SUITY123/newslens-ai-bert)"
    )

    st.markdown(
        "[View source code on GitHub](https://github.com/Suity234/NewsLens-AI)"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(textwrap.dedent("""
    <div style="text-align:center;color:#8192aa;padding:15px;">
        <b>NewsLens-AI</b> · Transformer-based News Intelligence<br>
        Fine-tuned BERT · PyTorch · Hugging Face · Streamlit
    </div>
    """).strip(), unsafe_allow_html=True)
