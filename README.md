# 🔍 LLM Hallucination Detector
### 100% Local · No API Keys · No Internet Required After Setup

> Decomposes LLM answers into atomic claims, retrieves Wikipedia evidence via FAISS, and verdicts each claim using a local DeBERTa NLI model.

---

## 📁 Project Structure

```
hallucination-detector/
├── app.py                        # Streamlit UI (run this)
├── requirements.txt
├── modules/
│   ├── __init__.py
│   ├── claim_decomposer.py       # spaCy-based claim extraction
│   ├── evidence_retriever.py     # FAISS + sentence-transformers + Wikipedia
│   ├── nli_engine.py             # DeBERTa NLI verdict engine (local)
│   └── scorer.py                 # Hallucination score aggregator
├── corpus/                       # Auto-created on first run (FAISS index)
└── evaluation/
    └── benchmark.py              # TruthfulQA evaluation script
```

---

## 🚀 VS Code Setup (Step by Step)

### 1. Open in VS Code

```bash
mkdir hallucination-detector
cd hallucination-detector
code .
```

### 2. Create virtual environment

Open the VS Code terminal (Ctrl + `) and run:

```bash
python -m venv venv

# Activate:
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 5. Run the app

```bash
streamlit run app.py
```

**First run:** Builds the Wikipedia FAISS corpus index (~3 min) and downloads the DeBERTa NLI model (~180MB). Both are cached to disk — subsequent runs start instantly.

---

## 🧠 How It Works

```
Input: Question + LLM Answer
        ↓
[1] Claim Decomposer     spaCy sentence splitter + heuristic filter
        ↓
[2] Evidence Retriever   FAISS + all-MiniLM-L6-v2 → Wikipedia chunks
        ↓
[3] NLI Verdict Engine   DeBERTa-v3-base → SUPPORTED / CONTRADICTED / UNVERIFIABLE
        ↓
[4] Scorer               Aggregates into hallucination % + risk level
        ↓
[5] Streamlit UI         Visual dashboard with per-claim breakdown
```

---

## 🛠️ Tech Stack (All Free, All Local)

| Component | Tool | Size |
|-----------|------|------|
| Sentence segmentation | spaCy `en_core_web_sm` | ~15MB |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | ~80MB |
| Vector store | FAISS CPU | — |
| NLI model | `cross-encoder/nli-deberta-v3-base` | ~180MB |
| Knowledge base | Wikipedia (35 topics, ~4000 chunks) | ~50MB |
| UI | Streamlit + Plotly | — |

**Total disk usage:** ~330MB (one-time download, cached after first run)

---

## 📊 Evaluation on TruthfulQA

```bash
cd evaluation
python benchmark.py
```

Reports Precision, Recall, F1 for SUPPORTED / CONTRADICTED / UNVERIFIABLE classes, plus a confusion matrix.

---

## 💡 Extending the Knowledge Base

Add a new topic at runtime without rebuilding:

```python
from modules.evidence_retriever import EvidenceRetriever
r = EvidenceRetriever()
r.add_topic("Elon Musk")   # fetches Wikipedia and adds to FAISS index
```

Or force a full rebuild:

```python
r = EvidenceRetriever(rebuild_corpus=True)
```

---

## 🎯 Resume / Interview Talking Point

> *"Built an end-to-end hallucination detection pipeline that runs fully offline. Uses spaCy for atomic claim extraction, FAISS-based semantic retrieval over a Wikipedia corpus, and a DeBERTa cross-encoder to NLI-classify each claim as supported, contradicted, or unverifiable. Evaluated on TruthfulQA with Precision/Recall/F1 reporting per class."*
