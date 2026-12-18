# 🤖 AI Resume Screener

An interactive Streamlit application that evaluates, scores, and ranks candidate resumes against target job roles or custom job descriptions using **TF-IDF vectorization**, **cosine similarity**, and a **weighted multi-factor scoring pipeline**.

---

## 📌 Overview

Recruiters and hiring managers often need to screen hundreds of profiles across multiple criteria—technical skills, experience, education, project volume, and certifications. This project automates that workflow in two modes:

1. **Batch Candidate Ranking:** Filters a structured candidate dataset by job role, computes TF-IDF cosine similarity against role requirements (or a custom job description), combines normalized profile features into a `0–100` score, and exports the ranked shortlist as CSV.
2. **Live PDF Resume Evaluation:** Extracts text from an uploaded PDF resume (`PyPDF2`), transforms it using the pre-fitted `TfidfVectorizer` and `MinMaxScaler` (without refitting or leaking single-row statistics), and reports both a **Pure Skill Match (%)** and an **Overall Weighted Score** alongside matched target keywords.

---

## 🚀 Features

- **Role Filtering & Custom JD Matching:** Screen candidates for default roles (`AI Researcher`, `Data Scientist`, `Software Engineer`, `Cybersecurity Analyst`) or paste/load a custom job description (`data/external/job_description.txt`).
- **Fit / Transform Separation:** Persists both `TfidfVectorizer` and `MinMaxScaler` in `models/` during dataset processing and applies transform-only inference for uploaded PDFs.
- **Weighted Multi-Factor Scoring (`0–100`):**
  - Skills Similarity: `40%`
  - Experience (Years): `20%`
  - Education Level: `15%`
  - Projects Count: `15%`
  - Certifications: `10%`
- **Resilient PDF Parsing:** Safely skips empty/scanned PDF pages (`None` text) and warns cleanly when no readable text is present.
- **Transparent Resume Breakdown:** Separates pure TF-IDF skill similarity from optional profile inputs so scores are never artificially inflated.
- **CSV Export:** One-click download of the ranked candidate table.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Web UI:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `MinMaxScaler`, `cosine_similarity`)
- **PDF Parsing:** PyPDF2
- **Model Persistence:** Joblib
- **Testing:** Pytest

---

## 📂 Project Structure

```text
ai_resume_screener/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   │   └── ai_resume_dataset_2025.csv
│   ├── processed/
│   │   └── cleaned_resume_data.csv
│   └── external/
│       └── job_description.txt
├── models/
│   ├── tfidf_vectorizer.pkl
│   └── minmax_scaler.pkl
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── similarity.py
│   ├── scoring.py
│   ├── ranking.py
│   └── resume_parser.py
├── outputs/
│   ├── final_scores.csv
│   └── ranked_candidates.csv
├── tests/
│   ├── conftest.py
│   └── test_pipeline.py
└── utils/
    ├── __init__.py
    ├── config.py
    └── helper.py
```

---

## ⚙️ Setup & Run Instructions

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ai_resume_screener
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

### 5. Run unit tests

```bash
pip install pytest
pytest -v
```

---

## 📊 Expected Dataset Schema

The default dataset at `data/raw/ai_resume_dataset_2025.csv` uses the following columns:

| Column | Type | Used in Scoring | Description |
| :--- | :--- | :---: | :--- |
| `Resume_ID` | Integer | No | Unique candidate identifier |
| `Name` | String | Display | Candidate full name |
| `Skills` | String | Yes (`40%`) | Comma-separated technical skills |
| `Experience (Years)` | Numeric | Yes (`20%`) | Years of relevant experience |
| `Education` | String | Yes (`15%`) | Highest degree (`PhD`, `MBA`, `M.Tech`, `B.Tech`, `B.Sc`, etc.) |
| `Projects Count` | Numeric | Yes (`15%`) | Number of completed projects |
| `Certifications` | String | Yes (`10%`) | Certifications held (blank/`None` scored as `0`, otherwise `1`) |
| `Job Role` | String | Filter | Target role category |
| `Recruiter Decision` | String | No | Historical hiring label (`Hire` / `Reject`) |
| `Salary Expectation ($)` | Numeric | No | Expected annual compensation |
| `AI Score (0-100)` | Numeric | Display | Baseline dataset score for comparison |

---

## 📸 Screenshots

> Drop your app screenshots in a `screenshots/` folder and update the paths below.

- **Candidate Ranking Dashboard**  
  `![Candidate Ranking Dashboard](screenshots/ranking_dashboard.png)`

- **PDF Resume Upload & Match Breakdown**  
  `![PDF Resume Evaluation](screenshots/pdf_resume_match.png)`

---

## 💡 What I Learned & Future Improvements

### What I Learned
- **Preventing Inference-Time Leakage & Scaler Collapse:** Fitting `TfidfVectorizer` and `MinMaxScaler` during single-resume inference overwrites vocabulary weights and collapses single-row `MinMaxScaler` outputs to `0`. Separating `fit` from `transform` and persisting both artifacts ensures consistent, reproducible scoring.
- **Unbiased Evaluation & Edge-Case Handling:** Real-world PDFs frequently contain scanned pages (`extract_text() -> None`) or vary in length, and hardcoded profile defaults or flat keyword boosts skew cross-role comparisons. Separating pure TF-IDF skill match from optional profile inputs makes scoring transparent and fair.

### Future Improvements
- Replace keyword TF-IDF with dense semantic embeddings (e.g., `sentence-transformers`) to capture synonyms and contextual phrasing in full-text resumes.
- Add automated skill, experience, and degree entity extraction from unstructured PDF resumes.
- Support multi-PDF batch upload and side-by-side candidate comparison charts.
