"""Dark navy glassmorphism design system for DOCU AI — Document Intelligence.

Centralizing CSS here keeps layout components clean and maintainable while
reproducing the target dashboard's colors, borders, spacing, and hierarchy.
"""

from __future__ import annotations

import streamlit as st

_DOCU_AI_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-deep: #060d1f;
    --bg-sidebar: #081226;
    --glass-bg: rgba(13, 24, 48, 0.72);
    --glass-bg-hover: rgba(18, 33, 64, 0.85);
    --glass-border: rgba(56, 189, 248, 0.16);
    --glass-border-strong: rgba(34, 211, 238, 0.55);
    --accent-cyan: #22d3ee;
    --accent-blue: #3b82f6;
    --accent-purple: #818cf8;
    --text-primary: #eef4ff;
    --text-secondary: #9fb0cc;
    --text-muted: #6c80a2;
    --radius-lg: 16px;
    --radius-md: 12px;
    --radius-sm: 8px;
}

/* Global canvas & typography */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--text-primary);
}

.stApp {
    background:
        radial-gradient(circle at 18% 0%, rgba(14, 116, 144, 0.18), transparent 42%),
        radial-gradient(circle at 88% 8%, rgba(79, 70, 229, 0.16), transparent 36%),
        radial-gradient(circle at 50% 100%, rgba(30, 64, 175, 0.14), transparent 45%),
        var(--bg-deep) !important;
}

/* Hide Streamlit chrome clutter while keeping sidebar collapse usable */
#MainMenu, footer, [data-testid="stAppDeployButton"] {
    visibility: hidden !important;
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 1.8rem !important;
}

/* Main workspace padding */
.block-container {
    max-width: 1440px !important;
    padding: 0.8rem 1.8rem 1.8rem 1.8rem !important;
}

/* Left Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071124 0%, #060e1f 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.14) !important;
    min-width: 245px !important;
    max-width: 265px !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding: 0.85rem 0.85rem 0.85rem 0.85rem !important;
}

/* Brand block in sidebar */
.docu-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 0.15rem 0.3rem 0.7rem 0.3rem;
    margin-bottom: 0.25rem;
}

.docu-logo-box {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, #22d3ee 0%, #3b82f6 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.32);
    flex-shrink: 0;
}

.docu-brand-title {
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    color: #f8fbff;
    line-height: 1.15;
}

.docu-brand-sub {
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--text-secondary);
    margin-top: 2px;
}

/* Sidebar navigation buttons */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 11px !important;
    color: #c2d1e8 !important;
    font-size: 0.90rem !important;
    font-weight: 500 !important;
    padding: 0.48rem 0.85rem !important;
    margin-bottom: 0.12rem !important;
    transition: all 0.18s ease !important;
}

section[data-testid="stSidebar"] .stButton > button > div {
    width: 100% !important;
    text-align: left !important;
    display: flex !important;
    justify-content: flex-start !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(34, 211, 238, 0.08) !important;
    border-color: rgba(34, 211, 238, 0.22) !important;
    color: #f8fbff !important;
}

/* Primary (active) sidebar button */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(14, 165, 233, 0.28) 0%, rgba(14, 116, 144, 0.10) 100%) !important;
    border: 1px solid rgba(34, 211, 238, 0.65) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.18), inset 3px 0 0 #22d3ee !important;
}

/* Bottom RAG Powered card */
.rag-powered-card {
    margin-top: 0.75rem;
    padding: 0.75rem 0.85rem;
    border-radius: 14px;
    background: rgba(14, 27, 54, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.18);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

.rag-powered-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #e6f6ff;
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 0.48rem;
}

.rag-powered-item {
    font-size: 0.74rem;
    color: #b7c8e2;
    display: flex;
    align-items: center;
    gap: 7px;
    margin-bottom: 0.32rem;
    line-height: 1.25;
}

.rag-check {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: rgba(16, 185, 129, 0.18);
    color: #34d399;
    font-size: 0.65rem;
    font-weight: 700;
    flex-shrink: 0;
}

/* Top header */
.docu-header-title {
    font-size: 1.68rem;
    font-weight: 700;
    color: #f8fbff;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0;
}

.docu-header-sub {
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin: 0.25rem 0 0.85rem 0;
}

.docu-avatar {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: linear-gradient(135deg, #22d3ee 0%, #3b82f6 100%);
    color: #041122;
    font-weight: 800;
    font-size: 0.92rem;
    box-shadow: 0 0 12px rgba(34, 211, 238, 0.35);
}

/* Glassmorphism KPI Stat Cards */
.kpi-card {
    background: linear-gradient(135deg, rgba(16, 30, 58, 0.80) 0%, rgba(10, 20, 42, 0.78) 100%);
    border: 1px solid rgba(56, 189, 248, 0.20);
    border-radius: 15px;
    padding: 0.95rem 1.05rem;
    display: flex;
    align-items: center;
    gap: 0.9rem;
    box-shadow: 0 10px 26px rgba(2, 8, 23, 0.38);
    backdrop-filter: blur(12px);
    min-height: 78px;
}

.kpi-card-purple {
    background: linear-gradient(135deg, rgba(46, 34, 92, 0.78) 0%, rgba(18, 23, 52, 0.86) 100%);
    border: 1px solid rgba(139, 92, 246, 0.42);
    box-shadow: 0 10px 26px rgba(76, 29, 149, 0.22);
}

.kpi-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: rgba(34, 211, 238, 0.14);
    border: 1px solid rgba(34, 211, 238, 0.28);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #38bdf8;
    font-size: 1.25rem;
    flex-shrink: 0;
}

.kpi-icon-purple {
    background: rgba(139, 92, 246, 0.20);
    border: 1px solid rgba(167, 139, 250, 0.45);
    color: #c4b5fd;
}

.kpi-value {
    font-size: 1.32rem;
    font-weight: 700;
    color: #f8fbff;
    line-height: 1.15;
}

.kpi-label {
    font-size: 0.74rem;
    color: var(--text-secondary);
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Glass container styling using Streamlit's bordered containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(12, 23, 46, 0.68) !important;
    border: 1px solid rgba(56, 189, 248, 0.18) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.40) !important;
}

/* Panel headings */
.panel-heading {
    font-size: 1.02rem;
    font-weight: 700;
    color: #f1f6ff;
    margin: 0 0 0.35rem 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

/* Document row cards */
.doc-row-card {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 0.6rem 0.72rem;
    border-radius: 12px;
    background: rgba(15, 29, 56, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.12);
    transition: all 0.16s ease;
    min-height: 54px;
}

.doc-row-card-selected {
    background: linear-gradient(90deg, rgba(14, 116, 144, 0.28) 0%, rgba(15, 29, 56, 0.85) 100%);
    border: 1px solid rgba(34, 211, 238, 0.75);
    box-shadow: 0 0 16px rgba(34, 211, 238, 0.18);
}

.doc-badge {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.66rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    flex-shrink: 0;
}

.doc-title {
    font-size: 0.83rem;
    font-weight: 600;
    color: #eef4ff;
    line-height: 1.2;
    word-break: break-word;
}

.doc-meta {
    font-size: 0.70rem;
    color: var(--text-secondary);
    margin-top: 3px;
}

/* Upload zone banner */
.upload-banner {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 0.45rem 0.3rem 0.2rem 0.3rem;
}

.upload-cloud-circle {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background: rgba(34, 211, 238, 0.12);
    border: 1px solid rgba(34, 211, 238, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    flex-shrink: 0;
}

.upload-banner-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #f1f6ff;
    margin: 0;
}

.upload-banner-sub {
    font-size: 0.76rem;
    color: var(--text-secondary);
    margin-top: 2px;
}

/* Style Streamlit file uploader dropzone cleanly */
section[data-testid="stFileUploaderDropzone"] {
    background: rgba(9, 19, 39, 0.72) !important;
    border: 1.5px dashed rgba(34, 211, 238, 0.42) !important;
    border-radius: 12px !important;
    padding: 0.55rem 0.9rem !important;
}

/* Primary cyan action buttons in main workspace */
.stApp .main .stButton > button[kind="primary"],
.stApp [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #06b6d4 0%, #22d3ee 100%) !important;
    color: #031524 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.30) !important;
    transition: all 0.16s ease !important;
}

.stApp [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
}

.stApp [data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"] {
    background: rgba(18, 33, 62, 0.75) !important;
    color: #d6e4fb !important;
    border: 1px solid rgba(56, 189, 248, 0.24) !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
}

.stApp [data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"]:hover {
    border-color: rgba(34, 211, 238, 0.55) !important;
    color: #ffffff !important;
}

/* Chat bubbles */
.chat-row-user {
    display: flex;
    justify-content: flex-end;
    align-items: flex-start;
    gap: 10px;
    margin: 0.65rem 0 0.25rem 0;
}

.chat-bubble-user {
    max-width: 82%;
    background: linear-gradient(135deg, rgba(30, 52, 92, 0.88) 0%, rgba(19, 36, 68, 0.90) 100%);
    border: 1px solid rgba(96, 165, 250, 0.28);
    border-radius: 14px 4px 14px 14px;
    padding: 0.78rem 1rem;
    color: #f1f6ff;
    font-size: 0.90rem;
    line-height: 1.5;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
}

.chat-avatar-user {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: rgba(148, 163, 184, 0.20);
    border: 1px solid rgba(148, 163, 184, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #e2e8f0;
    font-size: 0.82rem;
    flex-shrink: 0;
}

.chat-timestamp-right {
    text-align: right;
    font-size: 0.69rem;
    color: var(--text-muted);
    margin: 0.1rem 42px 0.55rem 0;
}

.chat-timestamp-left {
    text-align: left;
    font-size: 0.69rem;
    color: var(--text-muted);
    margin: 0.1rem 0 0.55rem 42px;
}

.chat-ai-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 0.35rem;
}

.chat-avatar-ai {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: linear-gradient(135deg, rgba(129, 140, 248, 0.90) 0%, rgba(34, 211, 238, 0.90) 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 0.92rem;
    box-shadow: 0 0 14px rgba(99, 102, 241, 0.42);
    flex-shrink: 0;
}

.chat-ai-name {
    font-size: 0.84rem;
    font-weight: 700;
    color: #38bdf8;
    letter-spacing: 0.03em;
}

.chat-ai-body {
    font-size: 0.90rem;
    line-height: 1.55;
    color: #e8f0fe;
}

.chat-ai-meta {
    font-size: 0.71rem;
    color: var(--text-muted);
    margin-top: 0.4rem;
}

/* Source citation row */
.source-card {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.55rem 0.75rem;
    border-radius: 10px;
    background: rgba(8, 17, 36, 0.82);
    border: 1px solid rgba(56, 189, 248, 0.20);
}

.source-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: #eef4ff;
    line-height: 1.2;
}

.source-meta {
    font-size: 0.71rem;
    color: var(--text-secondary);
    margin-top: 2px;
}

/* Auth screen card */
.auth-hero {
    text-align: center;
    padding: 1.2rem 0 0.6rem 0;
}

.auth-hero-title {
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    background: linear-gradient(90deg, #f8fbff 0%, #22d3ee 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0.4rem 0 0.25rem 0;
}

.auth-hero-sub {
    color: var(--text-secondary);
    font-size: 0.92rem;
    margin-bottom: 0.8rem;
}

/* Inputs */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: rgba(8, 18, 38, 0.85) !important;
    border: 1px solid rgba(56, 189, 248, 0.22) !important;
    border-radius: 10px !important;
    color: #f1f6ff !important;
}

/* Empty chat state */
.chat-empty-state {
    text-align: center;
    padding: 2.2rem 1rem;
    color: var(--text-secondary);
}

.chat-empty-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #e2eeff;
    margin-bottom: 0.35rem;
}

/* Responsive tweaks */
@media (max-width: 1100px) {
    .block-container {
        padding: 0.6rem 0.9rem 1.4rem 0.9rem !important;
    }
    .docu-header-title {
        font-size: 1.38rem;
    }
    .kpi-value {
        font-size: 1.12rem;
    }
}
</style>
"""


def inject_theme() -> None:
    """Inject the DOCU AI dark glassmorphism stylesheet into the active page."""
    st.markdown(_DOCU_AI_CSS, unsafe_allow_html=True)
