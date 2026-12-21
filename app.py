# app.py

import html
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

TOP_N_DISPLAY = 25


CUSTOM_CSS = """
<style>
/* ---------- Global App Surface ---------- */
html, body, [class*="css"] {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.08) 0%, transparent 38%),
        radial-gradient(circle at 88% 4%, rgba(20, 184, 166, 0.07) 0%, transparent 36%),
        #0B1120;
    color: #E2E8F0;
}

.block-container {
    padding-top: 0.75rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1420px;
}

/* Hide only menu/footer noise while keeping header & sidebar toggle fully accessible */
#MainMenu, footer {
    visibility: hidden;
    display: none;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    display: flex !important;
    color: #E2E8F0 !important;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1526 0%, #0A101E 100%);
    border-right: 1px solid #223047;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.1rem !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stRadio label p,
section[data-testid="stSidebar"] .stCheckbox label p {
    color: #CBD5E1 !important;
    font-size: 0.87rem;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.2rem 0 0.75rem 0;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid #1E293B;
}

.sidebar-logo {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(20, 184, 166, 0.22));
    border: 1px solid rgba(56, 189, 248, 0.42);
    color: #38BDF8;
    font-size: 0.95rem;
    font-weight: 700;
}

.sidebar-brand-title {
    color: #F8FAFC;
    font-size: 0.96rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.2;
}

.sidebar-brand-sub {
    color: #64748B;
    font-size: 0.71rem;
    font-weight: 500;
}

.sidebar-section-label {
    color: #94A3B8;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 0.8rem 0 0.3rem 0;
}

.sidebar-meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.26);
    color: #7DD3FC;
    font-size: 0.73rem;
    font-weight: 550;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    margin: 0.3rem 0 0.55rem 0;
}

.sidebar-weights-card {
    background: #111827;
    border: 1px solid #2A3548;
    border-radius: 12px;
    padding: 0.75rem 0.85rem;
    margin-top: 0.75rem;
}

.sidebar-weights-title {
    color: #CBD5E1;
    font-size: 0.73rem;
    font-weight: 600;
    margin-bottom: 0.45rem;
    letter-spacing: 0.03em;
}

.weight-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.77rem;
    color: #94A3B8;
    padding: 0.2rem 0;
    border-bottom: 1px solid rgba(42, 53, 72, 0.5);
}

.weight-row:last-child {
    border-bottom: none;
}

.weight-val {
    color: #E2E8F0;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

/* ---------- Compact Hero Header ---------- */
.hero-banner {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.1rem;
    flex-wrap: wrap;
    background: linear-gradient(135deg, #111A2E 0%, #0F172A 55%, #112233 100%);
    border: 1px solid #2A3548;
    border-radius: 14px;
    padding: 0.8rem 1.3rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.32);
}

.hero-eyebrow {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 0.18rem;
}

.hero-title {
    font-size: 1.42rem;
    font-weight: 750;
    color: #F8FAFC;
    letter-spacing: -0.025em;
    margin: 0 0 0.15rem 0;
    line-height: 1.15;
}

.hero-subtitle {
    font-size: 0.84rem;
    color: #94A3B8;
    margin: 0;
    line-height: 1.35;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(20, 184, 166, 0.42);
    border-radius: 999px;
    padding: 0.38rem 0.85rem;
    color: #5EEAD4;
    font-size: 0.79rem;
    font-weight: 600;
    white-space: nowrap;
}

.hero-badge-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #14B8A6;
    box-shadow: 0 0 8px rgba(20, 184, 166, 0.9);
}

/* ---------- KPI Summary Cards ---------- */
.kpi-card {
    background: #111827;
    border: 1px solid #2A3548;
    border-radius: 12px;
    padding: 0.72rem 1rem;
    height: 100%;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.kpi-card:hover {
    border-color: #3B4C66;
    transform: translateY(-1px);
}

.kpi-accent {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
}

.kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-size: 1.42rem;
    font-weight: 750;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}

.kpi-unit {
    font-size: 0.82rem;
    font-weight: 500;
    color: #64748B;
    margin-left: 0.14rem;
}

.kpi-sub {
    font-size: 0.74rem;
    color: #64748B;
    margin-top: 0.2rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ---------- Section Headers ---------- */
.section-spacer {
    height: 0.8rem;
}

.section-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #F1F5F9;
    letter-spacing: -0.015em;
    margin: 0;
    line-height: 1.25;
}

.section-caption {
    font-size: 0.79rem;
    color: #64748B;
    margin: 0.15rem 0 0.45rem 0;
    line-height: 1.35;
}

.target-chip {
    display: inline-block;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.24);
    color: #7DD3FC;
    border-radius: 6px;
    padding: 0.08rem 0.42rem;
    font-size: 0.73rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

/* ---------- Custom Candidate Rankings Table ---------- */
.table-card {
    background: #111827;
    border: 1px solid #2A3548;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.34);
}

.table-scroll {
    max-height: 365px;
    overflow-y: auto;
    overflow-x: auto;
}

.table-scroll::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

.table-scroll::-webkit-scrollbar-track {
    background: #0B1120;
}

.table-scroll::-webkit-scrollbar-thumb {
    background: #334155;
    border-radius: 999px;
}

.table-scroll::-webkit-scrollbar-thumb:hover {
    background: #475569;
}

.ranking-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    color: #E2E8F0;
    min-width: 960px;
}

.ranking-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: #0F172A;
    color: #94A3B8;
    font-size: 0.71rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    text-align: left;
    padding: 0.72rem 0.85rem;
    border-bottom: 1px solid #2A3548;
    white-space: nowrap;
}

.ranking-table tbody tr {
    border-bottom: 1px solid rgba(42, 53, 72, 0.65);
    transition: background-color 0.15s ease;
}

.ranking-table tbody tr:last-child {
    border-bottom: none;
}

.ranking-table tbody tr:hover {
    background: rgba(56, 189, 248, 0.06);
}

.ranking-table tbody td {
    padding: 0.62rem 0.85rem;
    vertical-align: middle;
}

.col-rank {
    width: 62px;
    white-space: nowrap;
}

.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 32px;
    height: 24px;
    padding: 0 0.45rem;
    border-radius: 7px;
    font-size: 0.76rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    background: #1E293B;
    color: #CBD5E1;
    border: 1px solid #334155;
}

.rank-top {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.2), rgba(20, 184, 166, 0.2));
    border-color: rgba(56, 189, 248, 0.45);
    color: #7DD3FC;
}

.col-name {
    font-weight: 600;
    color: #F8FAFC;
    white-space: nowrap;
}

.col-skills {
    color: #CBD5E1;
    font-size: 0.8rem;
    line-height: 1.35;
    min-width: 210px;
}

.col-num {
    color: #CBD5E1;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}

.edu-pill {
    display: inline-block;
    background: #1E293B;
    border: 1px solid #334155;
    color: #E2E8F0;
    font-size: 0.74rem;
    font-weight: 550;
    padding: 0.14rem 0.5rem;
    border-radius: 6px;
    white-space: nowrap;
}

.bar-cell {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    min-width: 128px;
}

.bar-track {
    flex: 1;
    height: 7px;
    background: #1E293B;
    border-radius: 999px;
    overflow: hidden;
    min-width: 68px;
}

.bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #38BDF8 0%, #14B8A6 100%);
}

.bar-val {
    font-size: 0.79rem;
    font-weight: 650;
    color: #E2E8F0;
    min-width: 38px;
    text-align: right;
    font-variant-numeric: tabular-nums;
}

.match-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 650;
    white-space: nowrap;
    letter-spacing: 0.01em;
}

.pill-excellent {
    color: #34D399;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.36);
}

.pill-strong {
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.36);
}

.pill-good {
    color: #FBBF24;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.34);
}

.table-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0.9rem;
    background: #0F172A;
    border-top: 1px solid #2A3548;
    font-size: 0.74rem;
    color: #64748B;
}

/* ---------- Bordered Streamlit Containers ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #111827;
    border: 1px solid #2A3548 !important;
    border-radius: 14px !important;
    padding: 1rem 1.2rem !important;
}

.panel-label {
    font-size: 0.81rem;
    font-weight: 650;
    color: #CBD5E1;
    margin-bottom: 0.4rem;
    letter-spacing: 0.01em;
}

.panel-hint {
    font-size: 0.75rem;
    color: #64748B;
    margin-top: 0.3rem;
    line-height: 1.4;
}

/* ---------- Inputs & Controls ---------- */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
.stTextArea textarea,
.stTextInput input,
.stNumberInput input {
    background-color: #0F172A !important;
    border-color: #2A3548 !important;
    color: #F1F5F9 !important;
    border-radius: 10px !important;
}

div[data-baseweb="select"] > div:hover,
.stTextArea textarea:hover,
.stTextInput input:hover {
    border-color: #38BDF8 !important;
}

/* ---------- Electric Blue Download CSV Button ---------- */
.stDownloadButton {
    display: flex;
    justify-content: flex-end;
}

.stDownloadButton > button {
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 10px !important;
    font-weight: 650 !important;
    font-size: 0.83rem !important;
    padding: 0.52rem 1.15rem !important;
    transition: transform 0.16s ease, filter 0.16s ease, box-shadow 0.16s ease !important;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.38) !important;
}

.stDownloadButton > button p,
.stDownloadButton > button span {
    color: #FFFFFF !important;
}

.stDownloadButton > button:hover {
    filter: brightness(1.1);
    transform: translateY(-2px);
    box-shadow: 0 7px 20px rgba(14, 165, 233, 0.45) !important;
}

.stDownloadButton > button:active {
    transform: translateY(0);
}

/* ---------- File Uploader Dropzone ---------- */
[data-testid="stFileUploaderDropzone"] {
    background: #0F172A !important;
    border: 1.5px dashed #334155 !important;
    border-radius: 12px !important;
    padding: 1.25rem 1rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #38BDF8 !important;
    background: rgba(56, 189, 248, 0.05) !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    color: #E2E8F0 !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    border-color: #38BDF8 !important;
    color: #38BDF8 !important;
}

/* ---------- Scorecard Cards ---------- */
.scorecard {
    background: #111827;
    border: 1px solid #2A3548;
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    height: 100%;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.28);
}

.scorecard-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
}

.scorecard-title {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94A3B8;
}

.scorecard-value {
    font-size: 2.15rem;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.03em;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}

.scorecard-denom {
    font-size: 0.96rem;
    font-weight: 500;
    color: #64748B;
    margin-left: 0.2rem;
}

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.progress-track {
    width: 100%;
    height: 9px;
    background: #1E293B;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.75rem 0 0.5rem 0;
}

.progress-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
}

.scorecard-foot {
    font-size: 0.77rem;
    color: #64748B;
}

/* ---------- Keyword Chips Card ---------- */
.keywords-card {
    background: #111827;
    border: 1px solid #2A3548;
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin-top: 0.8rem;
}

.keywords-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.65rem;
}

.keywords-title {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94A3B8;
}

.keywords-count {
    font-size: 0.74rem;
    font-weight: 600;
    color: #5EEAD4;
    background: rgba(20, 184, 166, 0.12);
    border: 1px solid rgba(20, 184, 166, 0.28);
    border-radius: 999px;
    padding: 0.15rem 0.58rem;
}

.chips-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.48rem;
}

.kw-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: rgba(56, 189, 248, 0.11);
    border: 1px solid rgba(56, 189, 248, 0.32);
    color: #BAE6FD;
    padding: 0.26rem 0.7rem;
    border-radius: 999px;
    font-size: 0.79rem;
    font-weight: 550;
}

.kw-empty {
    color: #64748B;
    font-size: 0.84rem;
    font-style: italic;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #1E293B !important;
    margin: 1.1rem 0 !important;
}
</style>
"""


def _score_theme(score_pct: float) -> tuple[str, str, str, str]:
    """Return (label, color, bg_rgba, border_rgba) for a 0-100 PDF score."""
    if score_pct >= 65.0:
        return (
            "Strong Match",
            "#10B981",
            "rgba(16, 185, 129, 0.14)",
            "rgba(16, 185, 129, 0.38)",
        )
    if score_pct >= 35.0:
        return (
            "Moderate Match",
            "#F59E0B",
            "rgba(245, 158, 11, 0.14)",
            "rgba(245, 158, 11, 0.38)",
        )
    return (
        "Needs Improvement",
        "#F87171",
        "rgba(248, 113, 113, 0.14)",
        "rgba(248, 113, 113, 0.38)",
    )


def _table_status_pill(final_score: float) -> tuple[str, str]:
    """Return (label, css_class) for candidate ranking table status pills."""
    if final_score >= 80.0:
        return "Excellent Match", "pill-excellent"
    if final_score >= 60.0:
        return "Strong Match", "pill-strong"
    return "Good Match", "pill-good"


def _render_kpi_card(
    label: str,
    value: str,
    sub: str,
    accent: str,
    unit: str = "",
) -> str:
    unit_html = f'<span class="kpi-unit">{html.escape(unit)}</span>' if unit else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-accent" style="background:{accent};"></div>'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}{unit_html}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        f'</div>'
    )


def _render_scorecard(
    title: str,
    value_text: str,
    pct: float,
    footer_text: str,
    denom: str = "",
    badge_label: str | None = None,
) -> str:
    clamped = max(0.0, min(100.0, pct))
    default_label, color, bg, border = _score_theme(clamped)
    pill_text = badge_label if badge_label is not None else default_label
    denom_html = f'<span class="scorecard-denom">{html.escape(denom)}</span>' if denom else ""
    badge_html = (
        f'<span class="status-badge" '
        f'style="color:{color};background:{bg};border:1px solid {border};">'
        f'{html.escape(pill_text)}</span>'
    )
    return (
        f'<div class="scorecard">'
        f'<div class="scorecard-header">'
        f'<span class="scorecard-title">{html.escape(title)}</span>'
        f'{badge_html}'
        f'</div>'
        f'<div class="scorecard-value">{html.escape(value_text)}{denom_html}</div>'
        f'<div class="progress-track">'
        f'<div class="progress-fill" style="width:{clamped:.1f}%;background:{color};"></div>'
        f'</div>'
        f'<div class="scorecard-foot">{html.escape(footer_text)}</div>'
        f'</div>'
    )


def _render_rankings_table(df: pd.DataFrame, total_rows: int) -> str:
    """Render a scrollable, dark-slate HTML rankings table with gradient progress bars."""
    display_df = df.head(TOP_N_DISPLAY)
    has_ai_score = "AI Score (0-100)" in display_df.columns
    ai_header = "<th>AI Score</th>" if has_ai_score else ""

    rows_html = []
    for _, row in display_df.iterrows():
        rank_val = int(row.get("Rank", 0))
        rank_cls = "rank-badge rank-top" if rank_val <= 3 else "rank-badge"
        name_text = html.escape(str(row.get("Name", "—")))
        raw_skills = str(row.get("Skills", "")).strip()
        skills_formatted = ", ".join(s.strip().title() for s in raw_skills.split(",") if s.strip())
        skills_text = html.escape(skills_formatted if skills_formatted else "—")

        exp_val = float(row.get("Experience (Years)", 0))
        exp_text = f"{int(exp_val) if exp_val.is_integer() else exp_val:.1f} yrs"
        edu_text = html.escape(str(row.get("Education", "—")) or "—")
        proj_val = int(float(row.get("Projects Count", 0)))

        skill_pct = max(0.0, min(100.0, float(row.get("Skill_Score", 0.0)) * 100.0))
        final_score = max(0.0, min(100.0, float(row.get("Final_Score", 0.0))))
        status_label, status_cls = _table_status_pill(final_score)

        ai_cell = ""
        if has_ai_score:
            ai_val = row.get("AI Score (0-100)", "—")
            ai_text = f"{float(ai_val):.0f}" if pd.notna(ai_val) else "—"
            ai_cell = f'<td class="col-num">{ai_text}</td>'

        rows_html.append(
            f'<tr>'
            f'<td class="col-rank"><span class="{rank_cls}">#{rank_val}</span></td>'
            f'<td class="col-name">{name_text}</td>'
            f'<td class="col-num">{exp_text}</td>'
            f'<td><span class="edu-pill">{edu_text}</span></td>'
            f'<td class="col-num">{proj_val}</td>'
            f'<td class="col-skills">{skills_text}</td>'
            f'<td>'
            f'<div class="bar-cell">'
            f'<div class="bar-track"><div class="bar-fill" style="width:{skill_pct:.1f}%;"></div></div>'
            f'<span class="bar-val">{skill_pct:.0f}%</span>'
            f'</div>'
            f'</td>'
            f'<td>'
            f'<div class="bar-cell">'
            f'<div class="bar-track"><div class="bar-fill" style="width:{final_score:.1f}%;"></div></div>'
            f'<span class="bar-val">{final_score:.1f}</span>'
            f'</div>'
            f'</td>'
            f'{ai_cell}'
            f'<td><span class="match-pill {status_cls}">{status_label}</span></td>'
            f'</tr>'
        )

    if not rows_html:
        colspan = 10 if has_ai_score else 9
        body_html = (
            f'<tr><td colspan="{colspan}" style="text-align:center;color:#64748B;padding:1.5rem;">'
            f'No candidates match the selected role filter.</td></tr>'
        )
    else:
        body_html = "".join(rows_html)

    shown_count = len(display_df)
    footer_left = f"Showing top {shown_count} of {total_rows} ranked candidates"
    footer_right = "All rows included in Download CSV"

    return (
        f'<div class="table-card">'
        f'<div class="table-scroll">'
        f'<table class="ranking-table">'
        f'<thead><tr>'
        f'<th>Rank</th>'
        f'<th>Candidate</th>'
        f'<th>Experience</th>'
        f'<th>Education</th>'
        f'<th>Projects</th>'
        f'<th>Skills</th>'
        f'<th>Skill Match</th>'
        f'<th>Final Score</th>'
        f'{ai_header}'
        f'<th>Status</th>'
        f'</tr></thead>'
        f'<tbody>{body_html}</tbody>'
        f'</table>'
        f'</div>'
        f'<div class="table-footer">'
        f'<span>{html.escape(footer_left)}</span>'
        f'<span>{html.escape(footer_right)}</span>'
        f'</div>'
        f'</div>'
    )


def main():
    st.set_page_config(
        page_title="AI Resume Screener",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ---------------- LOAD DATASET ----------------
    df = load_dataset(DATA_PATH)
    cleaned_all_df = clean_data(df)

    # Fit and persist vectorizer & scaler on the full dataset once per run
    fit_features(cleaned_all_df, model_path=VECTORIZER_PATH, scaler_path=SCALER_PATH)

    # ---------------- SIDEBAR FILTERS & TARGET JD ----------------
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<div class="sidebar-logo">✦</div>'
            '<div>'
            '<div class="sidebar-brand-title">Resume Screener</div>'
            '<div class="sidebar-brand-sub">TF-IDF Analytics Suite</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Role Selection</div>', unsafe_allow_html=True)
        job_roles = sorted(df["Job Role"].dropna().unique())
        selected_role = st.selectbox(
            "Select Job Role",
            job_roles,
            help="Filter the candidate pool to a specific target job role.",
        )

        role_count = int((cleaned_all_df["Job Role"] == selected_role).sum())
        st.markdown(
            f'<div class="sidebar-meta-pill">● {role_count} candidates in cohort</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Matching Target</div>', unsafe_allow_html=True)
        jd_mode = st.radio(
            "Skill Matching Target",
            ["Default Role Keywords", "Custom Job Description"],
            help="Score candidates using built-in role skills or a custom job description.",
        )

        custom_jd = None
        using_custom_jd = False
        if jd_mode == "Custom Job Description":
            use_external_file = st.checkbox(
                f"Load from {JOB_DESCRIPTION_PATH}",
                value=False,
            )
            initial_jd = ""
            if use_external_file:
                initial_jd = load_job_description(JOB_DESCRIPTION_PATH)
                if not initial_jd:
                    st.warning(
                        f"`{JOB_DESCRIPTION_PATH}` is empty or missing. "
                        "Enter job description text below."
                    )

            custom_jd = st.text_area(
                "Custom Job Description / Required Skills",
                value=initial_jd,
                height=140,
                placeholder="e.g., Python, SQL, Machine Learning, PyTorch, NLP...",
            )
            if custom_jd.strip():
                using_custom_jd = True
            else:
                st.info("Enter text above or default role keywords will be used.")

        st.markdown(
            '<div class="sidebar-weights-card">'
            '<div class="sidebar-weights-title">Scoring Weights</div>'
            '<div class="weight-row"><span>Skill Similarity</span><span class="weight-val">40%</span></div>'
            '<div class="weight-row"><span>Experience</span><span class="weight-val">20%</span></div>'
            '<div class="weight-row"><span>Education</span><span class="weight-val">15%</span></div>'
            '<div class="weight-row"><span>Projects</span><span class="weight-val">15%</span></div>'
            '<div class="weight-row"><span>Certifications</span><span class="weight-val">10%</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    target_text = resolve_target_text(selected_role, custom_jd=custom_jd)
    active_target_badge = "Custom JD" if using_custom_jd else selected_role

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

    # ---------------- HERO HEADER BANNER ----------------
    st.markdown(
        '<div class="hero-banner">'
        '<div>'
        '<div class="hero-eyebrow">AI Talent Analytics</div>'
        '<h1 class="hero-title">AI Resume Screener</h1>'
        '<p class="hero-subtitle">'
        'Rank candidates and evaluate PDF resumes using TF-IDF skill similarity '
        'and weighted profile scoring.'
        '</p>'
        '</div>'
        f'<div class="hero-badge">'
        f'<span class="hero-badge-dot"></span>'
        f'<span>Target: {html.escape(active_target_badge)}</span>'
        f'</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ---------------- TOP KPI SUMMARY ROW ----------------
    total_candidates = len(ranked_df)
    if total_candidates > 0:
        top_final_score = float(ranked_df["Final_Score"].max())
        avg_final_score = float(ranked_df["Final_Score"].mean())
        top_skill_pct = float(ranked_df["Skill_Score"].max()) * 100.0
        top_candidate_name = (
            str(ranked_df["Name"].iloc[0]) if "Name" in ranked_df.columns else "Rank #1"
        )
    else:
        top_final_score = 0.0
        avg_final_score = 0.0
        top_skill_pct = 0.0
        top_candidate_name = "—"

    kpi1, kpi2, kpi3, kpi4 = st.columns(4, gap="medium")
    with kpi1:
        st.markdown(
            _render_kpi_card(
                label="Candidates Matched",
                value=f"{total_candidates}",
                sub=f"Role: {selected_role}",
                accent="linear-gradient(90deg, #38BDF8, #0EA5E9)",
            ),
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            _render_kpi_card(
                label="Top Final Score",
                value=f"{top_final_score:.2f}",
                unit="/ 100",
                sub=f"Leader: {top_candidate_name}",
                accent="linear-gradient(90deg, #10B981, #14B8A6)",
            ),
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            _render_kpi_card(
                label="Average Final Score",
                value=f"{avg_final_score:.2f}",
                unit="/ 100",
                sub="Filtered cohort mean",
                accent="linear-gradient(90deg, #F59E0B, #FBBF24)",
            ),
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            _render_kpi_card(
                label="Top Pure Skill Match",
                value=f"{top_skill_pct:.1f}%",
                sub="Peak TF-IDF cosine score",
                accent="linear-gradient(90deg, #14B8A6, #38BDF8)",
            ),
            unsafe_allow_html=True,
        )

    # ---------------- CANDIDATE RANKING & EXPORT AREA ----------------
    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)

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
    csv_data = final_display_df.to_csv(index=False).encode("utf-8")

    hdr_col, btn_col = st.columns([3.2, 1], vertical_alignment="center")
    with hdr_col:
        target_preview = target_text if len(target_text) <= 110 else f"{target_text[:107]}..."
        st.markdown(
            f'<div class="section-title">Ranked Candidates for {html.escape(selected_role)}</div>'
            f'<div class="section-caption">'
            f'Active matching target: '
            f'<span class="target-chip">{html.escape(target_preview)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with btn_col:
        st.download_button(
            label="⬇ Download CSV",
            data=csv_data,
            file_name=f"ranked_candidates_{selected_role.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

    st.markdown(
        _render_rankings_table(final_display_df, total_rows=total_candidates),
        unsafe_allow_html=True,
    )

    # ====================================================
    #               RESUME UPLOAD SECTION
    # ====================================================
    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Resume Screening Lab</div>'
        '<div class="section-caption">'
        'Pure Skill Match reflects TF-IDF cosine similarity only. '
        'Optionally provide profile details beside the uploader to compute the full weighted score.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        col_upload, col_profile = st.columns([1.05, 1.35], gap="large")

        with col_upload:
            st.markdown('<div class="panel-label">📄 Upload Resume (PDF)</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Upload resume to check match percentage",
                type=["pdf"],
                label_visibility="collapsed",
            )
            st.markdown(
                '<div class="panel-hint">'
                'Supports text-based PDF resumes. Empty or scanned image pages are skipped safely.'
                '</div>',
                unsafe_allow_html=True,
            )

        with col_profile:
            st.markdown(
                '<div class="panel-label">Optional Candidate Profile Details (for Weighted Score)</div>',
                unsafe_allow_html=True,
            )
            p_row1_col1, p_row1_col2 = st.columns(2, gap="medium")
            with p_row1_col1:
                candidate_experience = st.number_input(
                    "Experience (Years)",
                    min_value=0,
                    max_value=50,
                    value=0,
                    step=1,
                )
            with p_row1_col2:
                candidate_projects = st.number_input(
                    "Projects Count",
                    min_value=0,
                    max_value=50,
                    value=0,
                    step=1,
                )

            p_row2_col1, p_row2_col2 = st.columns(2, gap="medium")
            with p_row2_col1:
                candidate_education = st.selectbox(
                    "Education",
                    ["Other", "B.Sc", "B.Tech", "M.Tech", "MBA", "PhD"],
                )
            with p_row2_col2:
                candidate_certs = st.text_input(
                    "Certifications",
                    value="",
                    placeholder="e.g., AWS Certified",
                )

            st.markdown(
                '<div class="panel-hint">'
                'Defaults remain uninflated (0 yrs, 0 projects, Other, none) unless provided.'
                '</div>',
                unsafe_allow_html=True,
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
        skill_pct = round(skill_score * 100.0, 2)

        st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)

        score_col1, score_col2 = st.columns(2, gap="medium")
        with score_col1:
            st.markdown(
                _render_scorecard(
                    title="Pure Skill Match (TF-IDF)",
                    value_text=f"{skill_pct:.2f}%",
                    pct=skill_pct,
                    footer_text=f"Cosine similarity against {active_target_badge}",
                ),
                unsafe_allow_html=True,
            )
        with score_col2:
            st.markdown(
                _render_scorecard(
                    title="Weighted Overall Score",
                    value_text=f"{overall_score:.2f}",
                    denom="/ 100",
                    pct=overall_score,
                    footer_text="Skills 40% · Exp 20% · Edu 15% · Proj 15% · Cert 10%",
                ),
                unsafe_allow_html=True,
            )

        if matched_keywords:
            chips_html = "".join(
                f'<span class="kw-chip">✓ {html.escape(kw)}</span>'
                for kw in matched_keywords
            )
            count_text = f"{len(matched_keywords)} found"
            body_html = f'<div class="chips-wrap">{chips_html}</div>'
        else:
            count_text = "0 found"
            body_html = (
                '<div class="kw-empty">'
                'No exact target keywords were found in the extracted resume text.'
                '</div>'
            )

        st.markdown(
            f'<div class="keywords-card">'
            f'<div class="keywords-header">'
            f'<span class="keywords-title">Matched Target Keywords</span>'
            f'<span class="keywords-count">{count_text}</span>'
            f'</div>'
            f'{body_html}'
            f'</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
