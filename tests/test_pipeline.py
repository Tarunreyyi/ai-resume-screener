import joblib
import numpy as np
import pandas as pd
import pytest

from modules.feature_engineering import (
    build_features,
    fit_features,
    transform_features,
)
from modules.preprocessing import clean_data, clean_skills
from modules.ranking import rank_candidates
from modules.resume_parser import (
    NO_READABLE_TEXT_MESSAGE,
    extract_text_from_pdf,
    has_readable_text,
)
from modules.scoring import calculate_final_scores
from modules.similarity import (
    calculate_skill_similarity,
    get_matched_keywords,
    load_job_description,
    resolve_target_text,
)


# ------------------------------------------------------------------
# 1. Preprocessing Tests
# ------------------------------------------------------------------
def test_clean_skills_normalizes_whitespace_and_case():
    raw = "  Python ,  Machine Learning , , SQL ,  C++  "
    assert clean_skills(raw) == "python,machine learning,sql,c++"


def test_clean_skills_handles_none_and_nan():
    assert clean_skills(None) == ""
    assert clean_skills(np.nan) == ""


def test_clean_data_handles_invalid_numbers_and_none_certifications():
    df = pd.DataFrame(
        {
            "Skills": ["Python, SQL", None],
            "Experience (Years)": ["5", "invalid"],
            "Projects Count": [3, None],
            "Education": [" PhD ", None],
            "Certifications": ["None", "AWS Certified"],
        }
    )
    cleaned = clean_data(df)
    assert cleaned["Skills"].tolist() == ["python,sql", ""]
    assert cleaned["Experience (Years)"].tolist() == [5.0, 0.0]
    assert cleaned["Projects Count"].tolist() == [3.0, 0.0]
    assert cleaned["Education"].tolist() == ["PhD", ""]
    assert cleaned["Certifications"].tolist() == ["", "AWS Certified"]


# ------------------------------------------------------------------
# 2. Feature Engineering Fit vs. Transform Separation Tests
# ------------------------------------------------------------------
def test_fit_vs_transform_prevents_overwrite_and_single_row_collapse(tmp_path):
    vectorizer_path = str(tmp_path / "tfidf_vectorizer.pkl")
    scaler_path = str(tmp_path / "minmax_scaler.pkl")

    train_df = pd.DataFrame(
        {
            "Skills": ["python,sql,machine learning", "java,c++,react"],
            "Experience (Years)": [0.0, 10.0],
            "Projects Count": [0.0, 10.0],
            "Education": ["B.Sc", "PhD"],
            "Certifications": ["", "AWS Certified"],
        }
    )

    fitted_df, _ = build_features(
        train_df,
        model_path=vectorizer_path,
        scaler_path=scaler_path,
        fit=True,
    )
    assert fitted_df["Experience_Score"].tolist() == [0.0, 1.0]
    assert fitted_df["Projects_Score"].tolist() == [0.0, 1.0]

    saved_vocab_before = dict(joblib.load(vectorizer_path).vocabulary_)
    assert "java" in saved_vocab_before
    assert "c++" in saved_vocab_before

    # Single-row inference with unseen token "docker" and mid-range numeric values
    single_df = pd.DataFrame(
        {
            "Skills": ["python,docker"],
            "Experience (Years)": [5.0],
            "Projects Count": [5.0],
            "Education": ["M.Tech"],
            "Certifications": ["Google ML"],
        }
    )
    transformed_df, single_matrix = build_features(
        single_df,
        model_path=vectorizer_path,
        scaler_path=scaler_path,
        fit=False,
    )

    # Must NOT collapse single-row scaled values to 0.0
    assert transformed_df["Experience_Score"].iloc[0] == pytest.approx(0.5)
    assert transformed_df["Projects_Score"].iloc[0] == pytest.approx(0.5)
    assert transformed_df["Education_Score"].iloc[0] == 3
    assert transformed_df["Certification_Score"].iloc[0] == 1

    # Saved vectorizer must NOT be overwritten by single-row inference
    saved_vocab_after = dict(joblib.load(vectorizer_path).vocabulary_)
    assert saved_vocab_after == saved_vocab_before
    assert "docker" not in saved_vocab_after
    assert single_matrix.shape == (1, len(saved_vocab_before))


def test_transform_features_clips_out_of_range_numeric_inputs(tmp_path):
    vectorizer_path = str(tmp_path / "tfidf_vectorizer.pkl")
    scaler_path = str(tmp_path / "minmax_scaler.pkl")

    train_df = pd.DataFrame(
        {
            "Skills": ["python,sql", "java,sql"],
            "Experience (Years)": [0.0, 10.0],
            "Projects Count": [0.0, 10.0],
            "Education": ["B.Sc", "B.Tech"],
            "Certifications": ["", ""],
        }
    )
    fit_features(train_df, model_path=vectorizer_path, scaler_path=scaler_path)

    extreme_df = pd.DataFrame(
        {
            "Skills": ["python"],
            "Experience (Years)": [25.0],
            "Projects Count": [-2.0],
            "Education": ["PhD"],
            "Certifications": [""],
        }
    )
    transformed_df, _ = transform_features(
        extreme_df,
        model_path=vectorizer_path,
        scaler_path=scaler_path,
    )
    assert transformed_df["Experience_Score"].iloc[0] == pytest.approx(1.0)
    assert transformed_df["Projects_Score"].iloc[0] == pytest.approx(0.0)


def test_transform_features_raises_when_artifacts_missing(tmp_path):
    df = pd.DataFrame(
        {
            "Skills": ["python"],
            "Experience (Years)": [2.0],
            "Projects Count": [1.0],
            "Education": ["B.Sc"],
            "Certifications": [""],
        }
    )
    with pytest.raises(FileNotFoundError):
        transform_features(
            df,
            model_path=str(tmp_path / "missing_vec.pkl"),
            scaler_path=str(tmp_path / "missing_scaler.pkl"),
        )


# ------------------------------------------------------------------
# 3. Similarity Scoring & Custom JD Tests
# ------------------------------------------------------------------
def test_similarity_scoring_role_and_custom_jd(tmp_path):
    vectorizer_path = str(tmp_path / "tfidf_vectorizer.pkl")
    scaler_path = str(tmp_path / "minmax_scaler.pkl")

    candidates_df = pd.DataFrame(
        {
            "Skills": [
                "python,sql,machine learning,pandas",
                "cybersecurity,linux,networking",
                "java,c++,react,sql",
            ],
            "Experience (Years)": [3.0, 4.0, 5.0],
            "Projects Count": [4.0, 3.0, 6.0],
            "Education": ["M.Tech", "B.Tech", "B.Sc"],
            "Certifications": ["", "", ""],
        }
    )
    _, skill_matrix = fit_features(
        candidates_df,
        model_path=vectorizer_path,
        scaler_path=scaler_path,
    )

    # Default role matching
    ds_scores = calculate_skill_similarity(
        skill_matrix,
        selected_role="Data Scientist",
        model_path=vectorizer_path,
    )
    assert ds_scores.shape == (3,)
    assert np.all((ds_scores >= 0.0) & (ds_scores <= 1.0))
    assert ds_scores[0] > ds_scores[1]
    assert ds_scores[0] > ds_scores[2]

    # Custom JD overrides role keywords
    custom_scores = calculate_skill_similarity(
        skill_matrix,
        selected_role="Data Scientist",
        model_path=vectorizer_path,
        custom_jd="Looking for Java, C++, and React frontend skills",
    )
    assert custom_scores[2] > custom_scores[0]
    assert custom_scores[2] > custom_scores[1]


def test_load_job_description_and_matched_keywords(tmp_path):
    jd_file = tmp_path / "job_description.txt"
    jd_file.write_text("  Python, SQL, and C++ required  ", encoding="utf-8")

    loaded = load_job_description(str(jd_file))
    assert loaded == "Python, SQL, and C++ required"
    assert load_job_description(str(tmp_path / "nonexistent.txt")) == ""
    assert resolve_target_text("Data Scientist", custom_jd=loaded) == "python, sql, and c++ required"

    matched = get_matched_keywords("experienced in python and c++ development", loaded)
    assert matched == ["python", "c++"]


# ------------------------------------------------------------------
# 4. Weighted Scoring & Bounds Tests
# ------------------------------------------------------------------
def test_calculate_final_scores_bounds_and_ranking():
    df = pd.DataFrame(
        {
            "Name": ["Perfect", "Zero", "OutOfBounds", "Mid"],
            "Skill_Score": [1.0, 0.0, 2.0, 0.5],
            "Experience_Score": [1.0, 0.0, 1.5, 0.5],
            "Education_Score": [4, 0, 8, 2],
            "Projects_Score": [1.0, 0.0, 3.0, 0.5],
            "Certification_Score": [1, 0, 5, 0],
        }
    )
    scored = calculate_final_scores(df)

    assert scored.loc[0, "Final_Score"] == 100.0
    assert scored.loc[1, "Final_Score"] == 0.0
    assert 0.0 <= scored.loc[2, "Final_Score"] <= 100.0
    # Mid: 0.4*0.5 + 0.2*0.5 + 0.15*(2/4) + 0.15*0.5 + 0.1*0 = 0.45 -> 45.0
    assert scored.loc[3, "Final_Score"] == pytest.approx(45.0)

    ranked = rank_candidates(scored)
    assert ranked["Rank"].tolist() == [1, 2, 3, 4]
    assert ranked["Final_Score"].is_monotonic_decreasing


# ------------------------------------------------------------------
# 5. PDF Resume Parser None / Empty Handling Tests
# ------------------------------------------------------------------
def test_extract_text_from_pdf_skips_none_pages(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, _file):
            self.pages = [
                FakePage(None),
                FakePage("   "),
                FakePage("Python, TensorFlow, NLP"),
            ]

    monkeypatch.setattr("modules.resume_parser.PyPDF2.PdfReader", FakeReader)
    extracted = extract_text_from_pdf("dummy.pdf")
    assert extracted == "python, tensorflow, nlp"
    assert has_readable_text(extracted) is True


def test_extract_text_from_pdf_returns_clear_message_when_empty(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class EmptyReader:
        def __init__(self, _file):
            self.pages = [FakePage(None), FakePage("   \n  ")]

    monkeypatch.setattr("modules.resume_parser.PyPDF2.PdfReader", EmptyReader)
    extracted = extract_text_from_pdf("scanned.pdf")
    assert extracted == NO_READABLE_TEXT_MESSAGE
    assert has_readable_text(extracted) is False
