
# NewsLens-AI: Technical Documentation

## 1. System Overview

NewsLens-AI is an NLP application built around a fine-tuned
BERT Transformer model for automated news classification.

The system accepts a news article as text and predicts one
of four categories:

- World
- Sports
- Business
- Sci/Tech

The application uses Hugging Face Transformers for model
loading and tokenization, PyTorch for inference, and
Streamlit for its interactive interface.

## 2. System Architecture

The application follows this processing pipeline:

User Input
    |
    v
Streamlit Interface
    |
    v
Text Tokenization
    |
    v
Fine-tuned BERT Model
    |
    v
Classification Logits
    |
    v
Softmax Probability Calculation
    |
    v
Predicted Category and Confidence
    |
    v
Results Display

## 3. Transformer Model

The project uses BERT (Bidirectional Encoder Representations
from Transformers), a Transformer-based language model.

BERT processes text bidirectionally, allowing contextual
representations to incorporate information from both the
left and right sides of a token.

For this project, the pretrained model was fine-tuned for
four-class news classification.

The trained model is hosted on Hugging Face:

https://huggingface.co/SUITY123/newslens-ai-bert

## 4. Text Preprocessing and Tokenization

The application uses the Hugging Face AutoTokenizer to
convert input text into numerical model inputs.

The tokenizer prepares:
- Input token IDs.
- Attention masks.
- Padded and truncated sequences.

The application uses:
- Maximum sequence length: 512 tokens.
- Truncation: Enabled.
- Padding: Enabled.
- PyTorch tensor output.

## 5. Model Inference

The application loads the tokenizer and model using:

AutoTokenizer.from_pretrained()
AutoModelForSequenceClassification.from_pretrained()

The model is placed in evaluation mode using model.eval().

During inference, PyTorch's no_grad() context disables
gradient calculations because model training is not
performed during prediction.

The model produces classification logits.

Softmax is applied to convert these logits into class
probabilities.

The predicted class is selected using argmax.

The confidence score is calculated from the probability
of the predicted class.

## 6. Hardware Acceleration

The application checks whether CUDA is available.

- CUDA is used when an available GPU is detected.
- CPU is used as a fallback.

This allows the application to run on different hardware
configurations.

## 7. Evaluation Methodology

The model was evaluated using 7,600 unseen test examples.

The evaluation report includes:
- Accuracy
- Precision
- Recall
- F1-score
- Per-class support

A confusion matrix was also generated to visualize
classification outcomes.

### Overall Results

| Metric | Result |
|---|---:|
| Accuracy | 94.67% |
| Macro Precision | 94.69% |
| Macro Recall | 94.67% |
| Macro F1-score | 94.67% |

### Per-Class Results

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| World | 96.02% | 95.32% | 95.67% |
| Sports | 98.74% | 98.63% | 98.68% |
| Business | 92.61% | 91.05% | 91.83% |
| Sci/Tech | 91.38% | 93.68% | 92.52% |

### Evaluation Artifacts

The project stores its evaluation outputs in:

evaluation_results/

- classification_report.json
- confusion_matrix.png

## 8. Web Application

The Streamlit application provides an interactive interface
for submitting news articles and viewing classification
results.

The interface displays:
- Predicted category.
- Prediction confidence.
- Probability distribution across categories.

The application uses Streamlit resource caching to avoid
unnecessary repeated model loading.

## 9. Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| BERT | Contextual language representation |
| Hugging Face Transformers | Model and tokenizer |
| PyTorch | Deep learning inference |
| Streamlit | Web application |
| Pandas | Data handling |
| Google Colab | Development environment |
| Hugging Face Hub | Model hosting |

## 10. Reproducibility and Deployment

The trained model is hosted on Hugging Face, allowing the
Streamlit application to load it without requiring the
training process to run again.

The application can be launched with:

streamlit run app.py

Install the dependencies listed in requirements.txt
before launching the application.

## 11. Future Development

Potential improvements include:

- More detailed error analysis.
- Batch article classification.
- Additional model comparisons.
- Inference optimization.
- Expanded visualization capabilities.

---
NewsLens-AI | Technical Documentation
