# app.py

import streamlit as st
import pandas as pd

from modules.data_loader import load_dataset
from modules.preprocessing import clean_data
from modules.feature_engineering import fit_features, transform_features
from modules.similarity import (
    calculate_skill_similarity,
    get_matched_keywords,
    load_job_description,
    resolve_target_text,
)
from modules.scoring import calculate_final_scores
from modules.ranking import rank_candidates
from modules.resume_parser import extract_text_from_pdf, has_readable_text
from utils.config import (
    DATA_PATH,
    JOB_DESCRIPTION_PATH,
    SCALER_PATH,
    VECTORIZER_PATH,
)


def main():
    st.set_page_config(page_title="AI Resume Screener", layout="wide")
    st.title("🤖 AI Resume Screener")
    st.caption(
        "Rank candidates and evaluate PDF resumes using TF-IDF skill similarity "
        "and weighted profile scoring."
    )

    # ---------------- LOAD DATASET ----------------
    df = load_dataset(DATA_PATH)
    cleaned_all_df = clean_data(df)

    # Fit and persist vectorizer & scaler on the full dataset once per run
    fit_features(cleaned_all_df, model_path=VECTORIZER_PATH, scaler_path=SCALER_PATH)

    # ---------------- SIDEBAR FILTERS & TARGET JD ----------------
    st.sidebar.header("Filter & Matching Options")
    job_roles = sorted(df["Job Role"].dropna().unique())
    selected_role = st.sidebar.selectbox("Select Job Role", job_roles)

    jd_mode = st.sidebar.radio(
        "Skill Matching Target",
        ["Default Role Keywords", "Custom Job Description"],
    )

    custom_jd = None
    if jd_mode == "Custom Job Description":
        use_external_file = st.sidebar.checkbox(
            f"Load from {JOB_DESCRIPTION_PATH}",
            value=False,
        )
        initial_jd = ""
        if use_external_file:
            initial_jd = load_job_description(JOB_DESCRIPTION_PATH)
            if not initial_jd:
                st.sidebar.warning(
                    f"`{JOB_DESCRIPTION_PATH}` is empty or missing. "
                    "Enter job description text below."
                )

        custom_jd = st.sidebar.text_area(
            "Custom Job Description / Required Skills",
            value=initial_jd,
            height=150,
            placeholder="e.g., Python, SQL, Machine Learning, PyTorch, NLP...",
        )
        if not custom_jd.strip():
            st.sidebar.info("Enter text above or default role keywords will be used.")

    target_text = resolve_target_text(selected_role, custom_jd=custom_jd)

    # ---------------- FILTER & TRANSFORM ROLE DATA ----------------
    filtered_df = cleaned_all_df[cleaned_all_df["Job Role"] == selected_role].copy()
    featured_df, skill_matrix = transform_features(
        filtered_df,
        model_path=VECTORIZER_PATH,
        scaler_path=SCALER_PATH,
    )

    # ---------------- SKILL SIMILARITY ----------------
    skill_scores = calculate_skill_similarity(
        skill_matrix,
        selected_role,
        VECTORIZER_PATH,
        custom_jd=custom_jd,
    )
    featured_df["Skill_Score"] = skill_scores.round(4)

    # ---------------- FINAL SCORE & RANKING ----------------
    scored_df = calculate_final_scores(featured_df)
    ranked_df = rank_candidates(scored_df)

    # ---------------- DISPLAY ----------------
    st.subheader(f"Ranked Candidates for: {selected_role}")
    st.caption(f"Active matching target: `{target_text}`")

    display_cols = [
        "Rank",
        "Name",
        "Skills",
        "Experience (Years)",
        "Education",
        "Projects Count",
        "Skill_Score",
        "Final_Score",
        "AI Score (0-100)",
    ]
    available_cols = [c for c in display_cols if c in ranked_df.columns]
    final_display_df = ranked_df[available_cols]

    st.dataframe(final_display_df, width="stretch")

    # ---------------- DOWNLOAD CSV ----------------
    csv_data = final_display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download Ranked Candidates (CSV)",
        data=csv_data,
        file_name=f"ranked_candidates_{selected_role.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

    # ====================================================
    #               RESUME UPLOAD SECTION
    # ====================================================
    st.markdown("---")
    st.subheader("📄 Upload Resume (PDF)")
    st.caption(
        "Pure Skill Match reflects TF-IDF cosine similarity only. "
        "Optionally provide profile details below to compute the full weighted score."
    )

    with st.expander("Optional Candidate Profile Details (for Weighted Score)", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            candidate_experience = st.number_input(
                "Experience (Years)",
                min_value=0,
                max_value=50,
                value=0,
                step=1,
            )
        with col2:
            candidate_projects = st.number_input(
                "Projects Count",
                min_value=0,
                max_value=50,
                value=0,
                step=1,
            )
        with col3:
            candidate_education = st.selectbox(
                "Education",
                ["Other", "B.Sc", "B.Tech", "M.Tech", "MBA", "PhD"],
            )
        with col4:
            candidate_certs = st.text_input(
                "Certifications",
                value="",
                placeholder="e.g., AWS Certified",
            )

    uploaded_file = st.file_uploader(
        "Upload resume to check match percentage",
        type=["pdf"],
    )

    if uploaded_file is not None:
        resume_text = extract_text_from_pdf(uploaded_file)

        if not has_readable_text(resume_text):
            st.warning(resume_text)
            return

        resume_df = pd.DataFrame(
            {
                "Skills": [resume_text],
                "Experience (Years)": [candidate_experience],
                "Projects Count": [candidate_projects],
                "Education": [candidate_education],
                "Certifications": [candidate_certs],
            }
        )

        resume_df = clean_data(resume_df)
        resume_features, resume_matrix = transform_features(
            resume_df,
            model_path=VECTORIZER_PATH,
            scaler_path=SCALER_PATH,
        )

        skill_score = float(
            calculate_skill_similarity(
                resume_matrix,
                selected_role,
                VECTORIZER_PATH,
                custom_jd=custom_jd,
            )[0]
        )
        resume_features["Skill_Score"] = [skill_score]
        resume_scored = calculate_final_scores(resume_features)
        overall_score = float(resume_scored["Final_Score"].iloc[0])

        matched_keywords = get_matched_keywords(resume_text, target_text)

        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric("Pure Skill Match (TF-IDF)", f"{round(skill_score * 100, 2)}%")
        with metric_col2:
            st.metric("Weighted Overall Score", f"{overall_score:.2f} / 100")

        if matched_keywords:
            st.success(f"Matched Target Keywords: {', '.join(matched_keywords)}")
        else:
            st.info("No exact target keywords were found in the extracted resume text.")


if __name__ == "__main__":
    main()
