# 📰 NewsLens-AI
### Intelligent News Classification Using a Fine-Tuned BERT Transformer

[🚀 Live Demo](https://newslens-ai-ntlxy6nnopoc94zptt6mzy.streamlit.app/) | [🤗 Hugging Face Model](https://huggingface.co/SUITY123/newslens-ai-bert)
## 1. Project Overview

NewsLens-AI is a deep-learning application that automatically classifies news articles into four categories using a fine-tuned BERT (Bidirectional Encoder Representations from Transformers) model.

The system uses contextual language representations to understand article content and predict its most relevant category.

**Supported categories:**
- World
- Sports
- Business
- Sci/Tech

## 2. Key Features

- Fine-tuned BERT Transformer for text classification.
- Context-aware natural language processing.
- Four-category news classification.
- Prediction confidence scores.
- Category probability distribution visualization.
- Batch analysis capabilities.
- Model performance dashboard.
- Interactive Streamlit interface.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | Deep learning |
| BERT | Transformer architecture |
| Hugging Face Transformers | Model fine-tuning and inference |
| Pandas | Data processing |
| Scikit-learn | Model evaluation |
| Streamlit | Web application |
| Matplotlib | Evaluation visualization |

## 4. Model Performance

The fine-tuned BERT model was evaluated on an independent test set.

| Metric | Result |
|---|---:|
| Test Accuracy | **94.67%** |
| Test Samples | **7,600** |
| Classification Categories | **4** |

The evaluation workflow also includes:
- Precision
- Recall
- F1-score
- Confusion matrix

*Note: Additional metric values should be reported directly from the saved evaluation results.*

## 5. Model Architecture

The application follows this pipeline:

1. News article input.
2. Text preprocessing and tokenization.
3. BERT contextual representation.
4. Classification layer.
5. Softmax probability calculation.
6. Predicted category and confidence visualization.

## 6. Live Application

Try NewsLens-AI through the deployed Streamlit application:

[Open Live Application](https://newslens-ai-ntlxy6nnopoc94zptt6mzy.streamlit.app/)

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/Suity234/NewsLens-AI.git
cd NewsLens-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 8. Pre-trained Model

The fine-tuned BERT model is hosted on Hugging Face:

[SUITY123/newslens-ai-bert](https://huggingface.co/SUITY123/newslens-ai-bert)

## 9. Project Structure

```text
NewsLens-AI/
│
├── .streamlit/
├── docs/
├── evaluation_results/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Future Improvements

- Expand classification categories.
- Improve model generalization.
- Add multilingual news classification.
- Explore advanced Transformer architectures.
- Optimize inference performance.

## Author

**Suity234**

Artificial Intelligence | Machine Learning | Natural Language Processing | Deep Learning

GitHub: https://github.com/Suity234

Hugging Face: https://huggingface.co/SUITY123
