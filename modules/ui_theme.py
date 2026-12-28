# -*- coding: utf-8 -*-
"""
NeuroLens AI — Shared UI Theme & Layout Helpers
===============================================
Provides a unified Light and Dark theme for all Streamlit pages,
ensuring high contrast on native widgets, tables, alerts, and cards.
"""

import streamlit as st


def _get_palette(theme: str) -> dict:
    """Return color tokens for the selected theme ('light' or 'dark')."""
    if theme == "dark":
        return {
            "bg": "#0F172A",
            "surface": "#1E293B",
            "surface_alt": "#162032",
            "sidebar_bg": "#111827",
            "header_bg": "#111827",
            "border": "#334155",
            "border_subtle": "#1E293B",
            "text": "#F1F5F9",
            "text_muted": "#94A3B8",
            "heading": "#F8FAFC",
            "accent_blue": "#60A5FA",
            "accent_teal": "#2DD4BF",
            "btn_bg": "#2563EB",
            "btn_hover": "#1D4ED8",
            "btn_text": "#FFFFFF",
            "nav_active_bg": "#1E293B",
            "nav_active_text": "#60A5FA",
            "nav_hover_bg": "#1F2937",
            "notice_bg": "#292111",
            "notice_border": "#B45309",
            "notice_text": "#FDE68A",
            "bar_track": "#334155",
            "code_bg": "#0B1120",
        }
    return {
        "bg": "#F5F7FA",
        "surface": "#FFFFFF",
        "surface_alt": "#F8FAFC",
        "sidebar_bg": "#FFFFFF",
        "header_bg": "#FFFFFF",
        "border": "#CBD5E1",
        "border_subtle": "#E2E8F0",
        "text": "#1E293B",
        "text_muted": "#475569",
        "heading": "#0F172A",
        "accent_blue": "#1B365D",
        "accent_teal": "#0F766E",
        "btn_bg": "#1B365D",
        "btn_hover": "#142847",
        "btn_text": "#FFFFFF",
        "nav_active_bg": "#E8EEF6",
        "nav_active_text": "#1B365D",
        "nav_hover_bg": "#F1F5F9",
        "notice_bg": "#FFFBEB",
        "notice_border": "#D97706",
        "notice_text": "#451A03",
        "bar_track": "#E2E8F0",
        "code_bg": "#F1F5F9",
    }


def get_active_theme() -> str:
    """Return 'light' or 'dark' from session state."""
    if "nl_theme" not in st.session_state:
        st.session_state.nl_theme = "light"
    return st.session_state.nl_theme


def apply_theme() -> str:
    """Inject theme CSS for the current page and return the active theme name."""
    theme = get_active_theme()
    p = _get_palette(theme)

    st.markdown(
        f"""
        <style>
        /* Base canvas & typography */
        .stApp {{
            background-color: {p['bg']};
            color: {p['text']};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}

        /* Top header bar */
        [data-testid="stHeader"] {{
            background-color: {p['header_bg']};
            border-bottom: 1px solid {p['border_subtle']};
        }}
        [data-testid="stHeader"] * {{
            color: {p['text']} !important;
        }}

        .block-container {{
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: {p['sidebar_bg']};
            border-right: 1px solid {p['border_subtle']};
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {{
            color: {p['text']} !important;
        }}
        [data-testid="stSidebarNav"] a {{
            color: {p['text_muted']} !important;
            border-radius: 6px;
            margin: 2px 8px;
        }}
        [data-testid="stSidebarNav"] a:hover {{
            background-color: {p['nav_hover_bg']} !important;
            color: {p['heading']} !important;
        }}
        [data-testid="stSidebarNav"] a[aria-current="page"] {{
            background-color: {p['nav_active_bg']} !important;
            color: {p['nav_active_text']} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stSidebarNav"] span {{
            color: inherit !important;
        }}

        /* Explicit text contrast across markdown and widgets */
        .stApp p, .stApp li, .stApp span, .stApp label, .stApp td, .stApp th {{
            color: {p['text']};
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {p['text_muted']} !important;
        }}

        /* Headings */
        h1 {{
            color: {p['heading']} !important;
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }}
        h2 {{
            color: {p['accent_blue']} !important;
            font-size: 1.25rem;
            font-weight: 600;
            margin-top: 1.25rem;
        }}
        h3 {{
            color: {p['heading']} !important;
            font-size: 1.05rem;
            font-weight: 600;
        }}

        /* Clean surface panels */
        .nl-panel {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 8px;
            padding: 20px 24px;
            margin-bottom: 14px;
        }}
        .nl-panel-accent-blue {{
            border-top: 3px solid {p['accent_blue']};
        }}
        .nl-panel-accent-teal {{
            border-top: 3px solid {p['accent_teal']};
        }}

        /* Workflow / overview table */
        .nl-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }}
        .nl-table thead tr {{
            border-bottom: 1px solid {p['border']};
            text-align: left;
        }}
        .nl-table th {{
            padding: 9px 12px;
            color: {p['text_muted']} !important;
            font-weight: 600;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        .nl-table td {{
            padding: 10px 12px;
            border-bottom: 1px solid {p['border_subtle']};
            color: {p['text']} !important;
        }}
        .nl-table td.nl-stage {{
            font-weight: 600;
            color: {p['accent_blue']} !important;
        }}

        /* Alerts (warning/info/error) */
        [data-testid="stAlert"] {{
            background-color: {p['surface']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 6px;
        }}
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] li,
        [data-testid="stAlert"] span {{
            color: {p['text']} !important;
        }}
        [data-testid="stAlert"] code,
        [data-testid="stAlert"] pre {{
            background-color: {p['code_bg']} !important;
            color: {p['heading']} !important;
            border-radius: 4px;
        }}

        /* Page links styled as clean action buttons */
        [data-testid="stPageLink-NavLink"] {{
            background-color: {p['surface']} !important;
            border: 1px solid {p['accent_blue']} !important;
            border-radius: 6px !important;
            padding: 0.55rem 1rem !important;
            color: {p['accent_blue']} !important;
            font-weight: 600 !important;
            justify-content: center !important;
            transition: background-color 0.15s ease, color 0.15s ease;
        }}
        [data-testid="stPageLink-NavLink"] p,
        [data-testid="stPageLink-NavLink"] span {{
            color: {p['accent_blue']} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stPageLink-NavLink"]:hover {{
            background-color: {p['btn_bg']} !important;
            border-color: {p['btn_bg']} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stPageLink-NavLink"]:hover p,
        [data-testid="stPageLink-NavLink"]:hover span {{
            color: #FFFFFF !important;
        }}

        /* Educational notice */
        .nl-notice {{
            background-color: {p['notice_bg']};
            border: 1px solid {p['notice_border']};
            border-left: 4px solid {p['notice_border']};
            border-radius: 6px;
            padding: 14px 18px;
            font-size: 0.9rem;
            color: {p['notice_text']};
            line-height: 1.55;
            margin-top: 14px;
        }}
        .nl-notice strong, .nl-notice code {{
            color: {p['notice_text']} !important;
        }}

        /* Metric tiles */
        .nl-metric {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 8px;
            padding: 14px 18px;
        }}
        .nl-metric-label {{
            font-size: 0.76rem;
            color: {p['text_muted']};
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .nl-metric-value {{
            font-size: 1.35rem;
            font-weight: 700;
            color: {p['accent_blue']};
            margin-top: 4px;
        }}

        /* Architecture layer list */
        .nl-layer-row {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-left: 3px solid {p['accent_blue']};
            border-radius: 4px;
            padding: 9px 14px;
            margin-bottom: 6px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.85rem;
            color: {p['heading']};
        }}
        .nl-layer-note {{
            color: {p['text_muted']};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: 0.84rem;
        }}

        /* Probability bar track */
        .nl-bar-track {{
            background-color: {p['bar_track']};
            border-radius: 3px;
            height: 8px;
            margin-top: 3px;
        }}

        /* Primary buttons */
        div.stButton > button {{
            background-color: {p['btn_bg']};
            color: {p['btn_text']} !important;
            border: 1px solid {p['btn_bg']};
            border-radius: 6px;
            padding: 0.5rem 1.15rem;
            font-size: 0.9rem;
            font-weight: 600;
        }}
        div.stButton > button p,
        div.stButton > button span {{
            color: {p['btn_text']} !important;
        }}
        div.stButton > button:hover {{
            background-color: {p['btn_hover']};
            border-color: {p['btn_hover']};
            color: {p['btn_text']} !important;
        }}

        /* File uploader */
        [data-testid="stFileUploader"] {{
            background-color: {p['surface']};
            border: 1px dashed {p['border']};
            border-radius: 8px;
            padding: 10px 14px;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: {p['surface_alt']} !important;
            color: {p['text']} !important;
        }}
        [data-testid="stFileUploader"] button {{
            background-color: {p['surface']} !important;
            color: {p['accent_blue']} !important;
            border: 1px solid {p['accent_blue']} !important;
        }}

        /* Expanders */
        [data-testid="stExpander"] {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 6px;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary span {{
            color: {p['heading']} !important;
        }}

        /* Tabs */
        [data-baseweb="tab-list"] button {{
            color: {p['text_muted']} !important;
            font-weight: 500;
        }}
        [data-baseweb="tab-list"] button[aria-selected="true"] {{
            color: {p['accent_blue']} !important;
            font-weight: 600;
        }}

        /* Hide default Streamlit footer */
        footer {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return theme


def render_sidebar(active_note: str = "") -> None:
    """Render sidebar branding, theme toggle, and educational disclaimer."""
    theme = get_active_theme()
    p = _get_palette(theme)

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 4px 0 12px 0; border-bottom: 1px solid {p['border_subtle']}; margin-bottom: 12px;">
                <div style="font-size: 1.15rem; font-weight: 700; color: {p['heading']};">
                    NeuroLens AI
                </div>
                <div style="font-size: 0.82rem; color: {p['text_muted']}; margin-top: 2px;">
                    Medical Scan &amp; Report Assistant
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Dark / Light theme toggle
        is_dark = st.toggle(
            "Dark Theme",
            value=(theme == "dark"),
            key="nl_theme_toggle",
        )
        new_theme = "dark" if is_dark else "light"
        if new_theme != theme:
            st.session_state.nl_theme = new_theme
            st.rerun()

        if active_note:
            st.markdown(
                f"<div style='font-size:0.84rem; color:{p['text_muted']}; margin:10px 0 12px 0;'>"
                f"{active_note}</div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div style="margin-top: 12px; padding: 12px 14px; background: {p['surface_alt']};
                        border: 1px solid {p['border']}; border-radius: 6px;
                        font-size: 0.8rem; color: {p['text_muted']}; line-height: 1.5;">
                <strong style="color:{p['heading']};">Educational Prototype</strong><br>
                Built for academic demonstration only. Not intended for clinical diagnosis
                or medical decision-making.
            </div>
            """,
            unsafe_allow_html=True,
        )
