# modules/similarity.py

import os
import re
import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_JD_PATH = "data/external/job_description.txt"

# Default Role -> Skill mapping
ROLE_SKILLS = {
    "AI Researcher": "machine learning deep learning nlp tensorflow pytorch python transformers neural networks",
    "Data Scientist": "python sql machine learning data analysis pandas numpy statistics",
    "Software Engineer": "java c++ react sql data structures algorithms",
    "Cybersecurity Analyst": "cybersecurity networking ethical hacking linux security",
}


def load_job_description(file_path: str = DEFAULT_JD_PATH) -> str:
    """Load custom job description text from a file if it exists."""
    if not file_path or not os.path.exists(file_path):
        return ""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def resolve_target_text(selected_role: str, custom_jd: str | None = None) -> str:
    """
    Resolve the target text used for skill similarity matching.
    Uses custom_jd if non-empty; otherwise falls back to ROLE_SKILLS.
    """
    if custom_jd and custom_jd.strip():
        return custom_jd.strip().lower()
    return ROLE_SKILLS.get(selected_role, selected_role.lower())


def calculate_skill_similarity(
    skill_matrix,
    selected_role: str,
    model_path: str,
    custom_jd: str | None = None,
) -> np.ndarray:
    """
    Compare candidate skill vectors against the selected role keywords
    or a custom job description using TF-IDF + cosine similarity.
    """
    vectorizer = joblib.load(model_path)
    target_text = resolve_target_text(selected_role, custom_jd=custom_jd)
    target_vector = vectorizer.transform([target_text])

    similarities = cosine_similarity(skill_matrix, target_vector).flatten()
    return np.clip(similarities, 0.0, 1.0)


def get_matched_keywords(resume_text: str, target_text: str) -> list[str]:
    """
    Return target keywords present in resume_text for interpretable feedback.
    """
    if not resume_text or not target_text:
        return []
    resume_lower = resume_text.lower()
    tokens = re.findall(r"(?:c\+\+|c#|\b[a-z0-9]{2,}\b)", target_text.lower())
    seen = set()
    matched = []
    for token in tokens:
        if token in ENGLISH_STOP_WORDS:
            continue
        if token not in seen:
            seen.add(token)
            if token in {"c++", "c#"}:
                if token in resume_lower:
                    matched.append(token)
            elif re.search(rf"\b{re.escape(token)}\b", resume_lower):
                matched.append(token)
    return matched
