# 🎯 Resume-JD Matcher

> An NLP-powered web app that scores how well a resume matches a job description using sentence embeddings, highlights skill gaps, and runs a lightweight bias smoke-test.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36-red.svg)](https://streamlit.io)
[![sentence-transformers](https://img.shields.io/badge/sentence--transformers-all--MiniLM--L6--v2-orange.svg)](https://www.sbert.net)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## ✨ Features

| Feature | Description |
|---|---|
| **Match Scoring** | Semantic similarity via `all-MiniLM-L6-v2` sentence embeddings + cosine similarity |
| **Skill Gap Analysis** | 500+ skill taxonomy matched with spaCy PhraseMatcher → matched / missing / extra |
| **Named Entity Recognition** | spaCy NER extracts companies, dates, locations from both documents |
| **Section Breakdown** | Per-section similarity scores (Experience, Skills, Education, …) |
| **Highlighted Resume** | Resume text with matched keywords highlighted inline |
| **Bias Smoke-Test** | Controlled variants (name, pronoun, university) → score variance check |
| **Export Reports** | Download results as CSV or formatted PDF |
| **Professional UI** | Dark sidebar, Plotly gauge, skill pill tags, real-time interactivity |

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/resume-jd-matcher.git
cd resume-jd-matcher
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# macOS/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the spaCy language model

```bash
python -m spacy download en_core_web_sm
```

> **Optional (better NER accuracy, ~750MB):**
> ```bash
> python -m spacy download en_core_web_lg
> # Then update app.py: nlp = spacy.load("en_core_web_lg")
> ```

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501** 🎉

---

## 📂 Project Structure

```
resume-jd-matcher/
├── app.py                      # Streamlit entrypoint
├── requirements.txt            # Pinned dependencies
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── extractor.py            # PDF/DOCX/TXT text extraction
│   ├── preprocessor.py         # Cleaning, segmentation, section detection
│   ├── entity_extractor.py     # spaCy PhraseMatcher + NER
│   ├── embedder.py             # sentence-transformer embeddings
│   ├── matcher.py              # Cosine similarity + gap analysis
│   ├── bias_checker.py         # Bias variant generation + scoring
│   └── report_generator.py     # CSV/PDF export
│
├── data/
│   ├── skills_taxonomy.json    # 500+ skills across 14 categories
│   ├── sample_resumes/
│   │   ├── resume_data_scientist.txt
│   │   └── resume_software_engineer.txt
│   └── sample_jds/
│       ├── jd_ml_engineer.txt
│       └── jd_backend_engineer.txt
│
└── tests/
    ├── __init__.py
    ├── test_matcher.py
    └── test_bias_checker.py
```

---

## 🏗️ Architecture

```
User Input (Streamlit)
       │
       ├─── extractor.py ─────── pdfplumber / python-docx / txt
       │         │
       │   preprocessor.py ─── clean_text(), detect_sections()
       │         │
       │         ├── entity_extractor.py ─── PhraseMatcher (500+ skills)
       │         │                      └── spaCy NER (ORG, DATE, GPE…)
       │         │
       │         └── embedder.py ───────── SentenceTransformer
       │                   │               all-MiniLM-L6-v2 (384-dim)
       │                   │
       │              matcher.py ──── cosine_similarity (sklearn)
       │                   │           │
       │                   │      Gap Analysis
       │                   │      (matched / missing / extra skills)
       │                   │
       │              bias_checker.py ─ variant generation + scoring
       │
       └─── report_generator.py ─── CSV export (csv)
                                └── PDF export (fpdf2)
```

### Key Design Decisions

**Model choice — `all-MiniLM-L6-v2`**
- 80MB model, 384-dimensional embeddings
- Excellent semantic similarity performance (STS benchmarks)
- Fast inference: <1 second for a full resume on CPU
- Tradeoff: not fine-tuned on resume/JD domain data (acceptable for portfolio scope)

**spaCy model — `en_core_web_sm`**
- 12MB, fast startup
- PhraseMatcher is vocabulary-based (exact/LOWER match) — model size doesn't affect it
- NER accuracy is slightly lower than `en_core_web_lg` but sufficient for demo
- Upgrade path documented above

**Session state for UX**
- Streamlit reruns on every interaction; `st.session_state` persists results
- `@st.cache_resource` ensures models load once per server session (~15 seconds)

**Skills taxonomy**
- 500+ skills in a JSON file — easily extensible without code changes
- Organized by category for maintainability
- Loaded at startup; PhraseMatcher built once (cached)

---

## 🔬 Bias Smoke-Test — How It Works

> **Caveat:** This is a **lightweight fairness smoke-test**, not a formal algorithmic bias audit.

### What it does

1. Takes the uploaded resume as the baseline
2. Generates controlled variants by substituting **only** identity-adjacent signals:
   - **Names** (6 variants across gender and ethnic groups, drawn from audit study literature)
   - **Pronouns** (he/him, she/her, they/them)
   - **University prestige** (e.g., MIT → State University → Community College)
   - **Employment gaps** (no gap, 6-month gap, 1-year gap)
3. Runs the full matcher on each variant against the same JD
4. Reports score variance across variants
5. Flags if variance exceeds a configurable threshold (default: 3%)

### What it measures

Score variance across identity-adjacent signal swaps. A high variance suggests the matcher's semantic model has encoded associations between identity signals and professional language — which could be an artefact of pre-training data.

### What it does NOT measure

- Real-world recruiter bias
- Intersectional effects
- Statistical significance (sample size is too small)
- Calibrated fairness metrics (equalized odds, demographic parity, etc.)

### Interpreting results

| Variance | Interpretation |
|---|---|
| < 3% | Low sensitivity to tested signals — encouraging, but not conclusive |
| 3–7% | Moderate sensitivity — warrants investigation |
| > 7% | High sensitivity — model may be influenced by identity signals |

---

## 🧪 Running Tests

```bash
# Run all tests (unit tests run immediately; integration tests need models)
pytest tests/ -v

# Run only unit tests (no model dependency)
pytest tests/ -v -k "not Integration"

# Run with coverage
pip install pytest-cov
pytest tests/ -v --cov=src --cov-report=term-missing
```

### Test Coverage

| Module | What's tested |
|---|---|
| `matcher.py` | `compute_similarity` (identical/orthogonal/range), `compute_skill_overlap` (perfect/partial/empty/case/dedup), `highlight_text`, `analyze_match` (integration) |
| `bias_checker.py` | `generate_variants` (counts per category, text modification, pronoun swaps, gap text), `run_bias_check` (DataFrame structure, flagging, score ranges), `BiasCheckResult` fields |

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | 1.36 | Web UI framework |
| `spacy` | 3.7 | NLP (PhraseMatcher + NER) |
| `sentence-transformers` | 3.0 | Semantic embeddings |
| `scikit-learn` | 1.5 | Cosine similarity |
| `pdfplumber` | 0.11 | PDF text extraction |
| `python-docx` | 1.1 | DOCX text extraction |
| `plotly` | 5.22 | Interactive charts |
| `fpdf2` | 2.7 | PDF report generation |
| `pandas` | 2.2 | Data manipulation (bias check) |
| `numpy` | 1.26 | Numerical operations |
| `pytest` | 8.2 | Test framework |
| `torch` | 2.3 | PyTorch backend for sentence-transformers |

---

## 🎯 Usage Guide

### 1. Upload resume
Use the sidebar to upload your resume (`.pdf`, `.docx`, or `.txt`).

### 2. Add job description
Either paste the JD text directly into the sidebar text area, or switch to "Upload file" mode.

### 3. Configure settings
- **Strong match threshold**: Scores at/above this are flagged "Strong Match" (default: 60%)
- **Bias flag threshold**: Score variance above this triggers a bias flag (default: 3%)

### 4. Analyze
Click **🔍 Analyze**. The app will:
- Extract and clean text
- Extract skills and entities
- Generate sentence embeddings
- Compute match score and gap analysis
- Display results with interactive charts

### 5. Run Bias Check (optional)
Click **🚀 Run Bias Check** to test score sensitivity to identity signals.
*This takes 30–60 seconds as it runs the full pipeline on each variant.*

### 6. Download Report
Export results as CSV or PDF using the **Download Report** buttons.

---

## 🚢 Deploying

When deploying to Streamlit Community Cloud (or similar PaaS), you'll need to ensure the spaCy language model is downloaded. Since you can't run the `python -m spacy download` command interactively, the easiest way is to add the model's direct wheel URL to your `requirements.txt`:

```text
# Add this to the bottom of requirements.txt
https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl
```

**Note on PyTorch (CPU vs GPU):**
To avoid long build times and exceeding memory limits, deploy using the CPU-only version of PyTorch. In your `requirements.txt`, replace the `torch` line with:
```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.3.1
```

*(No additional OS-level packages via `packages.txt` are required for this app on Streamlit Cloud.)*

---

## 🛠️ Troubleshooting

**"Missing dependency: No module named 'spacy'" (or similar)**
- The app requires specific Python packages to run.
- **Fix**: Run `pip install -r requirements.txt` in your terminal.

**"spaCy model 'en_core_web_sm' not found."**
- The app uses spaCy for natural language processing, which requires downloading a language model separately after installing the `spacy` package.
- **Fix**: Run `python -m spacy download en_core_web_sm` in your terminal.

---

## ⚠️ Known Limitations

1. **PDF parsing**: Image-based (scanned) PDFs and password-protected PDFs cannot be parsed. Use text-based PDFs or convert to TXT/DOCX.
2. **Semantic model scope**: `all-MiniLM-L6-v2` is a general-purpose model, not fine-tuned on resume/JD data. Scores should be interpreted directionally, not as absolute percentages.
3. **Skills taxonomy**: The 500+ skill list covers common tech/business roles well but may miss niche domain skills. Extend `data/skills_taxonomy.json` to improve coverage.
4. **Bias check scope**: The bias smoke-test is text-substitution based and covers a limited set of identity signals. It is not a formal bias audit.
5. **Language**: English only (spaCy `en_core_web_sm`).
6. **Performance**: The bias check runs the full pipeline ~20 times and takes 30–60 seconds on CPU. GPU acceleration (if available) will be used automatically by sentence-transformers.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [sentence-transformers](https://www.sbert.net/) by UKPLab
- [spaCy](https://spacy.io/) by Explosion AI
- [Streamlit](https://streamlit.io/) for the rapid UI framework
- Bias name variants inspired by [Bertrand & Mullainathan (2004)](https://www.nber.org/papers/w9873)

---

*Built as a portfolio project demonstrating: NLP pipeline design, sentence embeddings for semantic similarity, spaCy PhraseMatcher, Streamlit UI, and algorithmic fairness concepts.*
#   R e s u m e - J D - M a t c h e r  
 