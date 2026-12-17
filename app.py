
import streamlit as st
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "SUITY123/newslens-ai-bert"

st.set_page_config(
    page_title="NewsLens-AI",
    page_icon="📰",
    layout="wide"
)

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device

tokenizer, model, device = load_model()

st.title("📰 NewsLens-AI")
st.subheader("Intelligent News Classification System")
st.write(
    "Powered by a fine-tuned BERT Transformer model. "
    "Classify news articles into four categories."
)

st.divider()

article = st.text_area(
    "Paste your news article below:",
    height=200,
    placeholder="Enter or paste a news article here..."
)

if st.button("🔍 Classify Article", type="primary"):

    if not article.strip():
        st.warning("Please enter a news article first.")

    else:
        with st.spinner("Analyzing your article..."):

            inputs = tokenizer(
                article,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            with torch.no_grad():
                outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits, dim=-1
            )[0]

            predicted_id = torch.argmax(probabilities).item()
            category = model.config.id2label[predicted_id]
            confidence = probabilities[predicted_id].item() * 100


        st.divider()
        st.subheader("📊 Classification Results")

        st.markdown(f"### Predicted Category: {category}")
        st.markdown(f"**Confidence: {confidence:.2f}%**")

        st.divider()
        st.subheader("Category Probability Distribution")

        labels = model.config.id2label

        for i in range(len(probabilities)):
            percentage = probabilities[i].item() * 100
            st.write(f"**{labels[i]}:** {percentage:.2f}%")

        st.success("Article classification completed!")

    st.divider()

st.caption("NewsLens-AI | BERT-Based News Classification")
