# modules/scoring.py

import os
import pandas as pd
from utils.helper import WEIGHTS


def calculate_final_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate weighted final score (0-100 scale).
    """
    df = df.copy()

    # Normalize education (1-4 -> 0.25-1.0, clamped to [0, 1])
    df["Education_Normalized"] = (df["Education_Score"] / 4.0).clip(0.0, 1.0)

    skill_score = df["Skill_Score"].clip(0.0, 1.0)
    experience_score = df["Experience_Score"].clip(0.0, 1.0)
    projects_score = df["Projects_Score"].clip(0.0, 1.0)
    certification_score = df["Certification_Score"].clip(0.0, 1.0)

    weighted_score = (
        WEIGHTS["skill"] * skill_score
        + WEIGHTS["experience"] * experience_score
        + WEIGHTS["education"] * df["Education_Normalized"]
        + WEIGHTS["projects"] * projects_score
        + WEIGHTS["certification"] * certification_score
    )

    # Convert to 0-100 scale
    df["Final_Score"] = (weighted_score * 100).clip(0.0, 100.0).round(2)

    return df


def save_final_scores(df: pd.DataFrame, output_path: str):
    """
    Save final scored dataset.
    """
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    df.to_csv(output_path, index=False)
