# Legal Summarizer — K-Means + BERT + LED

This app summarizes long legal documents using a hybrid approach:
1. **Embedding & Clustering (Extractive)**: BERT/Sentence-Transformers embeds each sentence; K-Means selects centroid sentences.
2. **Abstractive Refinement (Optional)**: A long-context model (e.g., LED) rewrites the extractive core into a fluent summary. Supports chunking for very long inputs.

---

## 🚀 Live Demo

You can try the app directly here:

➡️ **Hugging Face Space:**  
https://huggingface.co/spaces/harshitmahour360/Legal

---

## Quick Start (Hugging Face Spaces)

This repository is designed to run as a Hugging Face Space:

- **Space type:** Gradio
- Add `app.py` and `requirements.txt` to the Space.
- (Recommended) Enable a **GPU** for faster abstractive summarization with LED/Long models.

Once deployed, the Space will be available at your URL (for example):  
`https://huggingface.co/spaces/harshitmahour360/Legal`

---

## Quick Start (Local / Colab)

```bash
# Install dependencies
pip install -U gradio transformers accelerate sentence-transformers scikit-learn

# Run locally
python app.py
