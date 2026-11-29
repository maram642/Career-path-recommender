"""CareerPath AI Streamlit design system."""

from __future__ import annotations

from html import escape
from typing import Iterable

import streamlit as st


THEME_CSS = """
<style>
:root {
  --cp-ink: #17233c;
  --cp-muted: #68748a;
  --cp-primary: #4d61e8;
  --cp-primary-dark: #394bc6;
  --cp-teal: #20a997;
  --cp-lavender: #8b78ed;
  --cp-canvas: #f4f6fb;
  --cp-surface: #ffffff;
  --cp-border: #e5e9f2;
  --cp-shadow: 0 12px 32px rgba(25, 39, 72, 0.07);
  --cp-radius: 18px;
}

.stApp,
[data-testid="stAppViewContainer"] {
  background: var(--cp-canvas);
  color: var(--cp-ink);
  font-family: Inter, "Segoe UI", Arial, sans-serif;
}

[data-testid="stHeader"] {
  background: rgba(244, 246, 251, 0.94);
}

[data-testid="stMainBlockContainer"] {
  max-width: 1480px;
  padding: 2rem clamp(1.1rem, 3vw, 3rem) 3rem;
}

[data-testid="stSidebar"] {
  background: linear-gradient(165deg, #121d3b 0%, #17264a 55%, #1a3150 100%);
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}

[data-testid="stSidebar"] > div:first-child {
  padding: 1.5rem 1rem 1rem;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stCaption {
  color: #e6ebf7;
}

[data-testid="stSidebar"] .stRadio > label {
  color: #91a2c2;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.13em;
  text-transform: uppercase;
}

[data-testid="stSidebar"] .stRadio [role="radiogroup"] {
  gap: 0.32rem;
}

[data-testid="stSidebar"] .stRadio [role="radiogroup"] label {
  padding: 0.68rem 0.8rem;
  border-radius: 11px;
  transition: background 140ms ease, color 140ms ease;
}

[data-testid="stSidebar"] .stRadio [role="radiogroup"] label:hover {
  background: rgba(255, 255, 255, 0.08);
}

[data-testid="stSidebar"] .stRadio input {
  accent-color: #45d0b6;
}

.cp-brand {
  display: flex;
  align-items: center;
  gap: 0.72rem;
  margin: 0.2rem 0 1.65rem;
}

.cp-brand-mark {
  display: grid;
  width: 42px;
  height: 42px;
  place-items: center;
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 14px;
  background: linear-gradient(145deg, #6977ff, #39b9b1);
  color: #fff;
  font-size: 0.85rem;
  font-weight: 800;
  letter-spacing: -0.06em;
  box-shadow: 0 7px 18px rgba(30, 197, 177, 0.2);
}

.cp-brand-name {
  color: #fff;
  font-size: 1.02rem;
  font-weight: 750;
  letter-spacing: -0.025em;
}

.cp-brand-caption {
  margin-top: 0.15rem;
  color: #a9b5ce;
  font-size: 0.72rem;
}

.cp-sidebar-status {
  margin-top: 1.5rem;
  padding: 0.82rem 0.9rem;
  border: 1px solid rgba(255, 255, 255, 0.11);
  border-radius: 13px;
  background: rgba(255, 255, 255, 0.055);
}

.cp-sidebar-status-label {
  color: #a9b5ce;
  font-size: 0.67rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.cp-sidebar-status-value {
  margin-top: 0.3rem;
  color: #fff;
  font-size: 0.86rem;
  font-weight: 650;
}

.cp-sidebar-status-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  margin-right: 0.4rem;
  border-radius: 50%;
  background: #45d0b6;
  box-shadow: 0 0 0 4px rgba(69, 208, 182, 0.12);
}

.cp-page-header {
  margin: 0 0 1.45rem;
}

.cp-eyebrow {
  margin: 0 0 0.5rem;
  color: var(--cp-primary);
  font-size: 0.72rem;
  font-weight: 750;
  letter-spacing: 0.13em;
  text-transform: uppercase;
}

.cp-page-header h1 {
  margin: 0;
  color: var(--cp-ink);
  font-size: clamp(1.85rem, 3vw, 2.65rem);
  font-weight: 760;
  letter-spacing: -0.055em;
  line-height: 1.08;
}

.cp-page-header p {
  max-width: 780px;
  margin: 0.65rem 0 0;
  color: var(--cp-muted);
  font-size: 1rem;
  line-height: 1.65;
}

.cp-hero {
  position: relative;
  overflow: hidden;
  padding: clamp(1.7rem, 4vw, 3.35rem);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 26px;
  background:
    radial-gradient(circle at 88% 16%, rgba(52, 200, 185, 0.24), transparent 25%),
    radial-gradient(circle at 78% 92%, rgba(132, 117, 244, 0.22), transparent 32%),
    linear-gradient(118deg, #162347 0%, #263b71 58%, #315579 100%);
  box-shadow: 0 20px 48px rgba(29, 46, 89, 0.17);
  color: #fff;
}

.cp-hero .cp-eyebrow {
  color: #86e1d3;
}

.cp-hero h1 {
  max-width: 790px;
  margin: 0;
  color: #fff;
  font-size: clamp(2.2rem, 5vw, 4.1rem);
  font-weight: 780;
  letter-spacing: -0.065em;
  line-height: 1.02;
}

.cp-hero h1 span {
  color: #93e2d5;
}

.cp-hero p {
  max-width: 650px;
  margin: 1.1rem 0 0;
  color: #d3dcf0;
  font-size: 1.04rem;
  line-height: 1.7;
}

.cp-hero-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  margin-top: 1.4rem;
}

.cp-hero-pill {
  padding: 0.43rem 0.7rem;
  border: 1px solid rgba(255, 255, 255, 0.18);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.08);
  color: #e5ecfb;
  font-size: 0.75rem;
}

.cp-section-title {
  margin: 1.75rem 0 0.8rem;
  color: var(--cp-ink);
  font-size: 1.12rem;
  font-weight: 720;
  letter-spacing: -0.025em;
}

.cp-section-caption {
  margin: -0.42rem 0 1rem;
  color: var(--cp-muted);
  font-size: 0.87rem;
  line-height: 1.55;
}

.cp-panel {
  height: 100%;
  padding: 1.15rem 1.2rem;
  border: 1px solid var(--cp-border);
  border-radius: var(--cp-radius);
  background: var(--cp-surface);
  box-shadow: var(--cp-shadow);
}

.cp-panel-kicker {
  color: var(--cp-muted);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.cp-panel-title {
  margin: 0.35rem 0;
  color: var(--cp-ink);
  font-size: 1rem;
  font-weight: 720;
}

.cp-panel-copy {
  margin: 0;
  color: var(--cp-muted);
  font-size: 0.86rem;
  line-height: 1.55;
}

.cp-workflow-number {
  display: grid;
  width: 30px;
  height: 30px;
  margin-bottom: 0.7rem;
  place-items: center;
  border-radius: 10px;
  background: #eef0ff;
  color: var(--cp-primary);
  font-size: 0.78rem;
  font-weight: 800;
}

.cp-skill-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 0.48rem;
  margin: 0.5rem 0 0.9rem;
}

.cp-skill-tag {
  display: inline-flex;
  align-items: center;
  padding: 0.42rem 0.68rem;
  border: 1px solid #dfe5fb;
  border-radius: 999px;
  background: #f1f3ff;
  color: #3d4c9f;
  font-size: 0.78rem;
  font-weight: 620;
}

.cp-skill-tag--muted {
  border-color: #e5e9f0;
  background: #f7f8fb;
  color: #68748a;
}

.cp-rec-card {
  display: flex;
  gap: 1rem;
  align-items: flex-start;
  margin: 0.75rem 0;
  padding: 1.05rem 1.15rem;
  border: 1px solid var(--cp-border);
  border-radius: 16px;
  background: var(--cp-surface);
  box-shadow: 0 7px 20px rgba(25, 39, 72, 0.045);
}

.cp-rec-rank {
  display: grid;
  flex: 0 0 34px;
  width: 34px;
  height: 34px;
  place-items: center;
  border-radius: 11px;
  background: #eef0ff;
  color: var(--cp-primary);
  font-size: 0.86rem;
  font-weight: 800;
}

.cp-rec-main {
  min-width: 0;
  flex: 1;
}

.cp-rec-title {
  margin: 0;
  color: var(--cp-ink);
  font-size: 1rem;
  font-weight: 720;
}

.cp-rec-meta {
  margin-top: 0.35rem;
  color: var(--cp-muted);
  font-size: 0.79rem;
}

.cp-rec-explanation {
  margin: 0.55rem 0 0;
  color: #526078;
  font-size: 0.86rem;
  line-height: 1.55;
}

.cp-rec-score {
  min-width: 88px;
  text-align: right;
}

.cp-rec-score strong {
  display: block;
  color: var(--cp-primary);
  font-size: 1.12rem;
  font-variant-numeric: tabular-nums;
}

.cp-rec-score span {
  color: var(--cp-muted);
  font-size: 0.69rem;
}

.cp-callout {
  padding: 0.85rem 1rem;
  border: 1px solid #dce5f6;
  border-radius: 13px;
  background: #f0f5ff;
  color: #425477;
  font-size: 0.86rem;
  line-height: 1.55;
}

.cp-callout-warning {
  border-color: #f1dfb7;
  background: #fff8e9;
  color: #755c25;
}

.cp-empty {
  padding: 2rem 1.25rem;
  border: 1px dashed #cfd7e6;
  border-radius: var(--cp-radius);
  background: rgba(255, 255, 255, 0.72);
  text-align: center;
}

.cp-empty-title {
  margin: 0;
  color: var(--cp-ink);
  font-size: 1rem;
  font-weight: 700;
}

.cp-empty-copy {
  max-width: 540px;
  margin: 0.4rem auto 0;
  color: var(--cp-muted);
  font-size: 0.87rem;
  line-height: 1.6;
}

.cp-coverage-label {
  display: flex;
  justify-content: space-between;
  gap: 0.75rem;
  margin: 0.2rem 0 0.6rem;
  color: var(--cp-muted);
  font-size: 0.82rem;
}

.cp-coverage-label strong {
  color: var(--cp-ink);
  font-variant-numeric: tabular-nums;
}

.cp-method-step {
  display: flex;
  gap: 0.9rem;
  align-items: flex-start;
  padding: 0.85rem 0;
  border-bottom: 1px solid var(--cp-border);
}

.cp-method-step:last-child {
  border-bottom: 0;
}

.cp-method-index {
  color: var(--cp-primary);
  font-size: 0.75rem;
  font-weight: 800;
  letter-spacing: 0.08em;
}

.cp-method-step strong {
  display: block;
  color: var(--cp-ink);
  font-size: 0.89rem;
}

.cp-method-step span {
  display: block;
  margin-top: 0.2rem;
  color: var(--cp-muted);
  font-size: 0.82rem;
  line-height: 1.5;
}

div[data-testid="stMetric"] {
  padding: 1rem 1.1rem;
  border: 1px solid var(--cp-border);
  border-radius: 15px;
  background: var(--cp-surface);
  box-shadow: 0 7px 20px rgba(25, 39, 72, 0.04);
}

div[data-testid="stMetricLabel"] {
  color: var(--cp-muted);
  font-size: 0.77rem;
}

div[data-testid="stMetricValue"] {
  color: var(--cp-ink);
  font-size: 1.55rem;
  font-weight: 760;
}

.stButton > button,
.stDownloadButton > button {
  min-height: 2.75rem;
  border-radius: 11px;
  font-weight: 680;
  transition: transform 120ms ease, box-shadow 120ms ease;
}

.stButton > button[kind="primary"] {
  border: 0;
  background: linear-gradient(105deg, var(--cp-primary), #6575f1);
  box-shadow: 0 8px 18px rgba(77, 97, 232, 0.2);
}

.stButton > button:hover,
.stDownloadButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 9px 18px rgba(25, 39, 72, 0.12);
}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
  border-radius: 11px;
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--cp-border);
  border-radius: 14px;
  overflow: hidden;
}

[data-testid="stProgressBar"] > div > div {
  background: linear-gradient(90deg, var(--cp-primary), var(--cp-teal));
}

[data-testid="stFooter"] {
  visibility: hidden;
}

@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"] {
    padding: 1.35rem 1.2rem 2rem;
  }
  .cp-hero {
    border-radius: 20px;
  }
}

@media (max-width: 640px) {
  .cp-hero {
    padding: 1.45rem;
  }
  .cp-rec-card {
    gap: 0.65rem;
    padding: 0.9rem;
  }
  .cp-rec-score {
    min-width: 70px;
  }
  .cp-rec-score strong {
    font-size: 0.98rem;
  }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_brand() -> None:
    st.sidebar.markdown(
        """
        <div class="cp-brand">
          <div class="cp-brand-mark">CP</div>
          <div>
            <div class="cp-brand-name">CareerPath AI</div>
            <div class="cp-brand-caption">Career intelligence workspace</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(model_name: str, model_loaded: bool) -> None:
    status_text = "Model ready" if model_loaded else "Model unavailable"
    safe_model = escape(model_name or "Not configured")
    dot = '<span class="cp-sidebar-status-dot"></span>' if model_loaded else ""
    st.sidebar.markdown(
        f"""
        <div class="cp-sidebar-status">
          <div class="cp-sidebar-status-label">Inference engine</div>
          <div class="cp-sidebar-status-value">{dot}{safe_model}</div>
          <div class="cp-brand-caption">{status_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="cp-page-header">
          <div class="cp-eyebrow">{escape(eyebrow)}</div>
          <h1>{escape(title)}</h1>
          <p>{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str, caption: str = "") -> None:
    safe_caption = (
        f'<p class="cp-section-caption">{escape(caption)}</p>' if caption else ""
    )
    st.markdown(
        f'<div class="cp-section-title">{escape(title)}</div>{safe_caption}',
        unsafe_allow_html=True,
    )


def render_skill_tags(
    labels: Iterable[str],
    muted: bool = False,
    empty_message: str = "No skills selected yet.",
) -> None:
    tags = [
        f'<span class="cp-skill-tag{" cp-skill-tag--muted" if muted else ""}">'
        f"{escape(str(label))}</span>"
        for label in labels
        if str(label).strip()
    ]
    if not tags:
        st.caption(empty_message)
        return
    st.markdown(
        f'<div class="cp-skill-tags">{"".join(tags)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="cp-empty">
          <p class="cp-empty-title">{escape(title)}</p>
          <p class="cp-empty-copy">{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
