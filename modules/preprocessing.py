# modules/preprocessing.py

import os
import pandas as pd

_EMPTY_CERT_VALUES = {"", "none", "nan", "na", "n/a", "null"}


def clean_skills(text: str) -> str:
    """
    Clean skills text:
    - Lowercase
    - Collapse extra whitespace
    - Drop empty entries and standardize comma separation
    """
    if text is None or pd.isna(text):
        return ""

    skills = [
        " ".join(skill.strip().lower().split())
        for skill in str(text).split(",")
    ]
    cleaned = [skill for skill in skills if skill]
    return ",".join(cleaned)


def clean_certification(value) -> str:
    """Normalize certification strings, treating missing/none placeholders as empty."""
    if value is None or pd.isna(value):
        return ""
    cleaned = str(value).strip()
    if cleaned.lower() in _EMPTY_CERT_VALUES:
        return ""
    return cleaned


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform full preprocessing on resume dataset.
    """
    df = df.copy()

    df["Skills"] = df["Skills"].apply(clean_skills)

    df["Experience (Years)"] = pd.to_numeric(
        df["Experience (Years)"],
        errors="coerce",
    ).fillna(0.0)

    df["Projects Count"] = pd.to_numeric(
        df["Projects Count"],
        errors="coerce",
    ).fillna(0.0)

    if "Education" in df.columns:
        df["Education"] = df["Education"].fillna("").astype(str).str.strip()

    df["Certifications"] = df["Certifications"].apply(clean_certification)

    return df


def save_cleaned_data(df: pd.DataFrame, output_path: str):
    """
    Save cleaned dataset to processed folder.
    """
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    df.to_csv(output_path, index=False)
