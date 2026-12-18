# modules/feature_engineering.py

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

DEFAULT_VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"
DEFAULT_SCALER_PATH = "models/minmax_scaler.pkl"

# Preserves standard 2+ char words while also keeping C++ and C# tokens.
SKILL_TOKEN_PATTERN = r"(?u)(?:c\+\+|c#|\b\w\w+\b)"

_EMPTY_CERT_VALUES = {"", "none", "nan", "na", "n/a", "null"}

# -----------------------------
# EDUCATION ENCODING MAP
# -----------------------------
EDUCATION_MAP = {
    "phd": 4,
    "doctorate": 4,
    "mba": 3,
    "m.tech": 3,
    "mtech": 3,
    "m.sc": 3,
    "msc": 3,
    "ms": 3,
    "masters": 3,
    "b.tech": 2,
    "btech": 2,
    "b.sc": 2,
    "bsc": 2,
    "b.e": 2,
    "be": 2,
    "bs": 2,
    "bachelors": 2,
}


def _resolve_scaler_path(model_path: str, scaler_path: str | None) -> str:
    if scaler_path is not None:
        return scaler_path
    model_dir = os.path.dirname(model_path) or "models"
    return os.path.join(model_dir, "minmax_scaler.pkl")


# -----------------------------
# TF-IDF FEATURE GENERATION
# -----------------------------
def fit_skill_vectorizer(df: pd.DataFrame, model_path: str = DEFAULT_VECTORIZER_PATH):
    """
    Fit a TfidfVectorizer on the Skills column and save it to disk.
    """
    vectorizer = TfidfVectorizer(
        token_pattern=SKILL_TOKEN_PATTERN,
        stop_words="english",
    )
    skill_matrix = vectorizer.fit_transform(df["Skills"].fillna(""))

    parent_dir = os.path.dirname(model_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    joblib.dump(vectorizer, model_path)

    return skill_matrix, vectorizer


def transform_skill_vectorizer(df: pd.DataFrame, model_path: str = DEFAULT_VECTORIZER_PATH):
    """
    Load a previously fitted TfidfVectorizer and transform the Skills column.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Fitted TF-IDF vectorizer not found at: {model_path}")

    vectorizer = joblib.load(model_path)
    skill_matrix = vectorizer.transform(df["Skills"].fillna(""))
    return skill_matrix, vectorizer


def generate_skill_features(
    df: pd.DataFrame,
    model_path: str = DEFAULT_VECTORIZER_PATH,
    fit: bool = True,
):
    """
    Convert Skills column into TF-IDF vectors (fit+save or load+transform).
    """
    if fit:
        return fit_skill_vectorizer(df, model_path)
    return transform_skill_vectorizer(df, model_path)


# -----------------------------
# EDUCATION ENCODING
# -----------------------------
def encode_education(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Education_Score"] = (
        df["Education"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(EDUCATION_MAP)
        .fillna(1)
    )
    return df


# -----------------------------
# NORMALIZE NUMERIC FEATURES
# -----------------------------
def fit_numeric_scaler(df: pd.DataFrame, scaler_path: str = DEFAULT_SCALER_PATH):
    """
    Fit a MinMaxScaler on Experience and Projects Count and save it to disk.
    """
    df = df.copy()
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["Experience (Years)", "Projects Count"]])
    df[["Experience_Score", "Projects_Score"]] = np.clip(scaled, 0.0, 1.0)

    parent_dir = os.path.dirname(scaler_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    return df, scaler


def transform_numeric_scaler(df: pd.DataFrame, scaler_path: str = DEFAULT_SCALER_PATH):
    """
    Load a fitted MinMaxScaler and transform Experience and Projects Count
    without refitting (prevents single-row inputs from collapsing to 0).
    """
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Fitted MinMaxScaler not found at: {scaler_path}")

    df = df.copy()
    scaler = joblib.load(scaler_path)
    scaled = scaler.transform(df[["Experience (Years)", "Projects Count"]])
    df[["Experience_Score", "Projects_Score"]] = np.clip(scaled, 0.0, 1.0)
    return df, scaler


def normalize_features(
    df: pd.DataFrame,
    scaler_path: str = DEFAULT_SCALER_PATH,
    fit: bool = True,
) -> pd.DataFrame:
    if fit:
        df, _ = fit_numeric_scaler(df, scaler_path)
    else:
        df, _ = transform_numeric_scaler(df, scaler_path)
    return df


# -----------------------------
# CERTIFICATION ENCODING
# -----------------------------
def encode_certification(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Certification_Score"] = df["Certifications"].apply(
        lambda x: 0
        if (x is None or pd.isna(x) or str(x).strip().lower() in _EMPTY_CERT_VALUES)
        else 1
    )
    return df


# -----------------------------
# COMPLETE FEATURE ENGINEERING
# -----------------------------
def fit_features(
    df: pd.DataFrame,
    model_path: str = DEFAULT_VECTORIZER_PATH,
    scaler_path: str | None = None,
):
    """
    Fit and persist TF-IDF vectorizer and MinMaxScaler on training/batch data.
    """
    resolved_scaler_path = _resolve_scaler_path(model_path, scaler_path)
    skill_matrix, _ = fit_skill_vectorizer(df, model_path)
    df = encode_education(df)
    df, _ = fit_numeric_scaler(df, resolved_scaler_path)
    df = encode_certification(df)
    return df, skill_matrix


def transform_features(
    df: pd.DataFrame,
    model_path: str = DEFAULT_VECTORIZER_PATH,
    scaler_path: str | None = None,
):
    """
    Transform new/single-resume data using pre-fitted TF-IDF vectorizer and MinMaxScaler.
    """
    resolved_scaler_path = _resolve_scaler_path(model_path, scaler_path)
    skill_matrix, _ = transform_skill_vectorizer(df, model_path)
    df = encode_education(df)
    df, _ = transform_numeric_scaler(df, resolved_scaler_path)
    df = encode_certification(df)
    return df, skill_matrix


def build_features(
    df: pd.DataFrame,
    model_path: str = DEFAULT_VECTORIZER_PATH,
    scaler_path: str | None = None,
    fit: bool = True,
):
    """
    Complete feature engineering pipeline.

    Args:
        df: Cleaned resume DataFrame.
        model_path: Path to save/load TfidfVectorizer.
        scaler_path: Path to save/load MinMaxScaler (defaults beside model_path).
        fit: When True, fits and saves transformers; when False, loads and transforms only.
    """
    if fit:
        return fit_features(df, model_path=model_path, scaler_path=scaler_path)
    return transform_features(df, model_path=model_path, scaler_path=scaler_path)
