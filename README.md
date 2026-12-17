# NewsLens-AI
### Intelligent News Classification Using Fine-Tuned BERT
[🚀 Live Demo](https://8502-m-s-use1b9-38jjo177k3kpe-b.us-east1.prod.r.colab.dev/)

NewsLens-AI is an advanced Natural Language Processing (NLP)
application that automatically classifies news articles into
four categories using a fine-tuned BERT Transformer model.

## 1. Project Overview

The system uses deep learning and Transformer-based NLP
to understand news text and predict its category.

Supported categories:
- World
- Sports
- Business
- Sci/Tech

## 2. Technologies

- Python
- PyTorch
- Hugging Face Transformers
- BERT
- Streamlit
- Pandas
- Scikit-learn
- Matplotlib

## 3. Model Architecture

The project uses a fine-tuned BERT model for
four-class sequence classification.

The model processes input text through tokenization,
Transformer-based contextual representations and
a classification head.

Maximum input length: 512 tokens.

Model repository:
https://huggingface.co/SUITY123/newslens-ai-bert

## 4. Model Evaluation

The model was evaluated on unseen test data.

| Metric | Score |
|---|---:|
| Accuracy | 94.67% |
| Macro Precision | 94.69% |
| Macro Recall | 94.67% |
| Macro F1-score | 94.67% |

### Per-category F1-score

| Category | F1-score |
|---|---:|
| World | 95.67% |
| Sports | 98.68% |
| Business | 91.83% |
| Sci/Tech | 92.52% |

Evaluation outputs:
- classification_report.json
- confusion_matrix.png

## 5. Web Application

The project includes an interactive Streamlit application.

Features:
- News article text input.
- Automatic category prediction.
- Prediction confidence.
- Probability distribution across all four categories.
- Real-time model inference.

## 6. Project Structure

NewsLens-AI/
|
|-- app.py
|-- app.py.backup
|-- tokenized_dataset.zip
|-- final_bert_model/
|-- bert_checkpoints/
|-- evaluation_results/
|   |-- classification_report.json
|   |-- confusion_matrix.png
|-- docs/
|   |-- TECHNICAL_DOCUMENTATION.md
|-- README.md
|-- requirements.txt

## 7. Installation

Clone the repository:

git clone https://github.com/SUITY123/NewsLens-AI.git

Navigate into the project:

cd NewsLens-AI

Install dependencies:

pip install -r requirements.txt

## 8. Run the Application

Launch the Streamlit application:

streamlit run app.py

The application will open in your browser.

The fine-tuned model is hosted on Hugging Face
and is loaded automatically by the application.

## 9. Results

The model achieved 94.67% accuracy on the unseen
evaluation dataset.

Sports achieved the highest F1-score,
while Business and Sci/Tech provide opportunities
for further improvement.

The application was successfully tested using
articles from all four categories.

## 10. Future Improvements

- Batch news classification.
- Advanced error analysis.
- Model comparison with other Transformer architectures.
- Semantic search and document retrieval.
- Further inference optimization.

## 11. Author

Developed as an advanced NLP and Deep Learning
portfolio project.

**Model:** Fine-tuned BERT Transformer  
**Model Hosting:** Hugging Face  
**Application:** Streamlit  
**Repository:** SUITY123/newslens-ai-bert
