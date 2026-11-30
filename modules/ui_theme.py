"""
NeuroLens AI — Shared UI Theme & Layout Helpers
===============================================
Centralizes CSS styling and sidebar branding so all pages share a
consistent, high-contrast, readable light interface.
"""

import streamlit as st


def apply_theme() -> None:
    """Inject the application stylesheet into the current Streamlit page."""
    st.markdown(
        """
        <style>
        /* Base canvas and typography */
        .stApp {
            background-color: #F7F8FA;
            color: #1E293B;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }

        /* Top header bar — match light theme instead of dark bar */
        [data-testid="stHeader"] {
            background-color: #FFFFFF;
            border-bottom: 1px solid #E2E8F0;
        }
        [data-testid="stHeader"] * {
            color: #1E293B !important;
        }

        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebarNav"] a {
            color: #334155 !important;
            border-radius: 6px;
            margin: 2px 8px;
        }
        [data-testid="stSidebarNav"] a:hover {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
        }
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background-color: #E8EEF6 !important;
            color: #1B365D !important;
            font-weight: 600 !important;
        }
        [data-testid="stSidebarNav"] span {
            color: inherit !important;
        }

        /* Explicit readable text defaults across markdown and widgets */
        .stApp p, .stApp li, .stApp span, .stApp label, .stApp td, .stApp th {
            color: #1E293B;
        }
        [data-testid="stCaptionContainer"] p {
            color: #475569 !important;
        }

        /* Headings */
        h1 {
            color: #0F172A !important;
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }
        h2 {
            color: #1B365D !important;
            font-size: 1.25rem;
            font-weight: 600;
            margin-top: 1.25rem;
        }
        h3 {
            color: #0F172A !important;
            font-size: 1.05rem;
            font-weight: 600;
        }

        /* Clean surface panels */
        .nl-panel {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 20px 24px;
            margin-bottom: 14px;
        }
        .nl-panel-accent-blue {
            border-top: 3px solid #1B365D;
        }
        .nl-panel-accent-teal {
            border-top: 3px solid #0F766E;
        }

        /* Alerts (warning/info/error) — ensure crisp dark text */
        [data-testid="stAlert"] {
            color: #1E293B !important;
            border-radius: 6px;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] li,
        [data-testid="stAlert"] span {
            color: #1E293B !important;
        }
        [data-testid="stAlert"] code,
        [data-testid="stAlert"] pre {
            background-color: rgba(15, 23, 42, 0.06) !important;
            color: #0F172A !important;
            border-radius: 4px;
        }

        /* Page links styled as clean action buttons */
        [data-testid="stPageLink-NavLink"] {
            background-color: #FFFFFF !important;
            border: 1px solid #1B365D !important;
            border-radius: 6px !important;
            padding: 0.55rem 1rem !important;
            color: #1B365D !important;
            font-weight: 600 !important;
            justify-content: center !important;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        [data-testid="stPageLink-NavLink"] p,
        [data-testid="stPageLink-NavLink"] span {
            color: #1B365D !important;
            font-weight: 600 !important;
        }
        [data-testid="stPageLink-NavLink"]:hover {
            background-color: #1B365D !important;
            color: #FFFFFF !important;
        }
        [data-testid="stPageLink-NavLink"]:hover p,
        [data-testid="stPageLink-NavLink"]:hover span {
            color: #FFFFFF !important;
        }

        /* Subtle educational notice */
        .nl-notice {
            background-color: #FFFBEB;
            border: 1px solid #FCD34D;
            border-left: 4px solid #D97706;
            border-radius: 6px;
            padding: 14px 18px;
            font-size: 0.9rem;
            color: #451A03;
            line-height: 1.55;
            margin-top: 14px;
        }

        /* Metric tiles */
        .nl-metric {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 14px 18px;
        }
        .nl-metric-label {
            font-size: 0.76rem;
            color: #475569;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .nl-metric-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #1B365D;
            margin-top: 4px;
        }

        /* Architecture layer list */
        .nl-layer-row {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 3px solid #1B365D;
            border-radius: 4px;
            padding: 9px 14px;
            margin-bottom: 6px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.85rem;
            color: #0F172A;
        }
        .nl-layer-note {
            color: #475569;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: 0.84rem;
        }

        /* Primary buttons */
        div.stButton > button {
            background-color: #1B365D;
            color: #FFFFFF !important;
            border: 1px solid #1B365D;
            border-radius: 6px;
            padding: 0.5rem 1.15rem;
            font-size: 0.9rem;
            font-weight: 600;
        }
        div.stButton > button p,
        div.stButton > button span {
            color: #FFFFFF !important;
        }
        div.stButton > button:hover {
            background-color: #142847;
            border-color: #142847;
            color: #FFFFFF !important;
        }

        /* File uploader */
        [data-testid="stFileUploader"] {
            background-color: #FFFFFF;
            border: 1px dashed #94A3B8;
            border-radius: 8px;
            padding: 10px 14px;
        }
        [data-testid="stFileUploader"] section {
            background-color: #F8FAFC !important;
            color: #1E293B !important;
        }
        [data-testid="stFileUploader"] button {
            background-color: #FFFFFF !important;
            color: #1B365D !important;
            border: 1px solid #1B365D !important;
        }

        /* Tabs */
        [data-baseweb="tab-list"] button {
            color: #475569 !important;
            font-weight: 500;
        }
        [data-baseweb="tab-list"] button[aria-selected="true"] {
            color: #1B365D !important;
            font-weight: 600;
        }

        /* Hide default Streamlit footer */
        footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(active_note: str = "") -> None:
    """Render consistent sidebar header and educational disclaimer."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 4px 0 12px 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 12px;">
                <div style="font-size: 1.15rem; font-weight: 700; color: #0F172A;">
                    NeuroLens AI
                </div>
                <div style="font-size: 0.82rem; color: #475569; margin-top: 2px;">
                    Medical Scan &amp; Report Assistant
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if active_note:
            st.markdown(
                f"<div style='font-size:0.84rem; color:#334155; margin-bottom:12px;'>{active_note}</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            """
            <div style="margin-top: 12px; padding: 12px 14px; background: #F8FAFC;
                        border: 1px solid #CBD5E1; border-radius: 6px;
                        font-size: 0.8rem; color: #334155; line-height: 1.5;">
                <strong style="color:#0F172A;">Educational Prototype</strong><br>
                Built for academic demonstration only. Not intended for clinical diagnosis
                or medical decision-making.
            </div>
            """,
            unsafe_allow_html=True,
        )
