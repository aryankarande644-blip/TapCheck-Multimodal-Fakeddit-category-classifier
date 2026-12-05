"""TapCheck visual theme: design tokens, global stylesheet and small HTML helpers.

Presentation only. Nothing here touches the model, preprocessing or decision engine.
Design system: "Minimalism & Swiss" style, navy + blue palette (UI UX Pro Max), dark
navy sidebar with a light workspace. All text/background pairs meet WCAG AA (4.5:1).

Every value placed into HTML by these helpers is escaped with html.escape, so user
text can never inject markup.
"""

from html import escape

import streamlit as st

# --------------------------------------------------
# DESIGN TOKENS
# --------------------------------------------------

COLORS = {
    "nav_bg": "#0F172A",
    "nav_hover": "#1E293B",
    "nav_text": "#E2E8F0",
    "nav_muted": "#94A3B8",
    "nav_indicator": "#38BDF8",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "surface": "#F1F5F9",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "text": "#0F172A",
    "text_muted": "#475569",
    "text_subtle": "#64748B",
    "primary": "#0369A1",
    "primary_hover": "#075985",
    "primary_soft": "#F0F9FF",
    "success": "#047857",
    "success_soft": "#ECFDF5",
    "warning": "#B45309",
    "warning_soft": "#FFFBEB",
    "danger": "#B91C1C",
    "danger_soft": "#FEF2F2",
}

# Series colours for model comparison charts (values are always printed on the bars).
MODEL_COLORS = {"Cosine Fusion": "#0369A1", "RoBERTa": "#0F766E", "ResNet50": "#94A3B8"}
METRIC_COLORS = ["#0369A1", "#0F766E", "#7C93B5", "#B45309", "#475569"]

FONT_SANS = '"Fira Sans", "Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif'
FONT_MONO = '"Fira Code", Consolas, "Cascadia Mono", "SFMono-Regular", Menlo, monospace'


# --------------------------------------------------
# GLOBAL STYLESHEET
# --------------------------------------------------

def _css():
    c = COLORS
    return f"""
<style>
/* Web fonts are optional: if offline, the system fonts in the stack are used. */
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500&family=Fira+Sans:wght@400;500;600;700&display=swap');

:root {{
  --tc-nav-bg: {c["nav_bg"]}; --tc-nav-hover: {c["nav_hover"]}; --tc-nav-text: {c["nav_text"]};
  --tc-nav-muted: {c["nav_muted"]}; --tc-nav-indicator: {c["nav_indicator"]};
  --tc-bg: {c["bg"]}; --tc-card: {c["card"]}; --tc-surface: {c["surface"]};
  --tc-border: {c["border"]}; --tc-border-strong: {c["border_strong"]};
  --tc-text: {c["text"]}; --tc-text-muted: {c["text_muted"]}; --tc-text-subtle: {c["text_subtle"]};
  --tc-primary: {c["primary"]}; --tc-primary-hover: {c["primary_hover"]}; --tc-primary-soft: {c["primary_soft"]};
  --tc-success: {c["success"]}; --tc-success-soft: {c["success_soft"]};
  --tc-warning: {c["warning"]}; --tc-warning-soft: {c["warning_soft"]};
  --tc-danger: {c["danger"]}; --tc-danger-soft: {c["danger_soft"]};
  --tc-radius: 12px; --tc-radius-sm: 8px;
  --tc-shadow: 0 1px 2px rgba(15,23,42,.06), 0 1px 3px rgba(15,23,42,.10);
  --tc-sans: {FONT_SANS}; --tc-mono: {FONT_MONO};
}}

/* ---------- base ---------- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"], button, input, textarea {{ font-family: var(--tc-sans); }}
[data-testid="stAppViewContainer"] {{ background: var(--tc-bg); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"] {{ display: none; }}
.block-container {{ padding-top: 2.25rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3, h4 {{ font-family: var(--tc-sans) !important; color: var(--tc-text); letter-spacing: -0.01em; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ line-height: 1.55; }}
[data-testid="stCaptionContainer"] {{ color: var(--tc-text-muted); }}
hr {{ border-color: var(--tc-border) !important; }}

/* ---------- sidebar (dark navy navigation) ---------- */
section[data-testid="stSidebar"] {{ background: var(--tc-nav-bg); border-right: 1px solid #1E293B; }}
section[data-testid="stSidebar"] > div:first-child {{ background: var(--tc-nav-bg); }}
section[data-testid="stSidebar"] * {{ color: var(--tc-nav-text); }}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{ color: var(--tc-nav-muted); }}
[data-testid="stSidebarCollapseButton"] svg, [data-testid="stSidebarCollapsedControl"] svg {{ color: var(--tc-nav-muted); }}
[data-testid="stSidebarUserContent"] {{ padding-top: 1.25rem; }}

.tc-brand {{ display: flex; align-items: center; gap: 12px; padding: 4px 4px 20px 4px;
  border-bottom: 1px solid #1E293B; margin-bottom: 16px; }}
.tc-brand-mark {{ width: 38px; height: 38px; border-radius: 10px; background: var(--tc-nav-indicator);
  display: flex; align-items: center; justify-content: center; flex-shrink: 0; }}
.tc-brand-mark .tc-icon {{ color: var(--tc-nav-bg) !important; font-size: 24px; }}
.tc-brand-name {{ font-size: 1.2rem; font-weight: 700; color: #FFFFFF !important; line-height: 1.2; }}
.tc-brand-sub {{ font-size: 0.8rem; color: var(--tc-nav-muted) !important; line-height: 1.3; }}
.tc-nav-heading {{ font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--tc-nav-muted) !important; padding: 0 4px; margin-bottom: 4px; }}

/* navigation = sidebar st.radio restyled as a list of 44px items */
section[data-testid="stSidebar"] [data-testid="stRadio"] > label {{ display: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; width: 100%; }}
section[data-testid="stSidebar"] [role="radiogroup"] > label {{
  display: flex; align-items: center; width: 100%; min-height: 44px; margin: 0; padding: 0 12px;
  border-radius: var(--tc-radius-sm); border-left: 3px solid transparent; cursor: pointer;
  transition: background-color 150ms ease, border-color 150ms ease; }}
section[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] > label:hover {{ background: var(--tc-nav-hover); }}
section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {{
  background: var(--tc-nav-hover); border-left-color: var(--tc-nav-indicator); }}
section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) * {{ color: #FFFFFF; font-weight: 600; }}
section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:focus-visible) {{
  outline: 2px solid var(--tc-nav-indicator); outline-offset: 2px; }}
section[data-testid="stSidebar"] [role="radiogroup"] p {{ font-size: 0.95rem; display: flex; align-items: center; gap: 10px; }}
section[data-testid="stSidebar"] [role="radiogroup"] [data-testid="stIconMaterial"] {{ font-size: 20px; color: var(--tc-nav-muted); }}
section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) [data-testid="stIconMaterial"] {{ color: var(--tc-nav-indicator); }}
.tc-scope {{ margin-top: 28px; padding: 12px; border: 1px solid #1E293B; border-radius: var(--tc-radius-sm);
  font-size: 0.8rem; line-height: 1.45; color: var(--tc-nav-muted) !important; }}
.tc-scope b {{ color: var(--tc-nav-text) !important; }}

/* ---------- cards (bordered containers + metrics) ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-card_"]) {{
  background: var(--tc-card); border-color: var(--tc-border) !important; border-radius: var(--tc-radius) !important;
  box-shadow: var(--tc-shadow); padding: 12px 14px; }}
[class*="st-key-card_"] [data-testid="stMetric"] {{ box-shadow: none; }}
[class*="st-key-card_flat"] [data-testid="stMetric"] {{ border: none; padding: 0; background: transparent; }}
[data-testid="stMetric"] {{ background: var(--tc-card); border: 1px solid var(--tc-border); border-radius: var(--tc-radius);
  padding: 16px 20px; box-shadow: var(--tc-shadow); height: 100%; }}
[data-testid="stMetricLabel"] p {{ font-size: 0.82rem !important; color: var(--tc-text-muted) !important; font-weight: 500; }}
[data-testid="stMetricValue"] {{ font-family: var(--tc-mono); color: var(--tc-text); font-size: 1.85rem; font-weight: 500; }}
[data-testid="stMetricValue"] > div {{ white-space: normal; overflow-wrap: anywhere; line-height: 1.25; }}
[data-testid="stMetricDelta"] {{ font-family: var(--tc-mono); }}

/* ---------- alerts: persistent, icon + text + colour ---------- */
[data-testid="stAlert"] > div {{ border-radius: var(--tc-radius-sm); border-left: 4px solid currentColor; }}
[data-testid="stAlertContentInfo"] {{ color: var(--tc-primary); }}
[data-testid="stAlertContentWarning"] {{ color: var(--tc-warning); }}
[data-testid="stAlertContentError"] {{ color: var(--tc-danger); }}
[data-testid="stAlertContentSuccess"] {{ color: var(--tc-success); }}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {{ color: var(--tc-text); }}

/* ---------- buttons, inputs, uploader ---------- */
.stButton > button, .stDownloadButton > button {{ min-height: 44px; border-radius: var(--tc-radius-sm);
  font-weight: 600; transition: background-color 150ms ease, border-color 150ms ease, box-shadow 150ms ease; }}
.stButton > button[kind="primary"] {{ background: var(--tc-primary); border-color: var(--tc-primary); color: #FFFFFF; }}
.stButton > button[kind="primary"]:hover {{ background: var(--tc-primary-hover); border-color: var(--tc-primary-hover); }}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{ outline: 2px solid var(--tc-primary); outline-offset: 2px; }}
[data-testid="stTextArea"] textarea {{ font-size: 1rem; line-height: 1.5; }}
[data-testid="stFileUploaderDropzone"] {{ background: var(--tc-surface); border: 1.5px dashed var(--tc-border-strong);
  border-radius: var(--tc-radius-sm); }}
[data-testid="stExpander"] details {{ border-radius: var(--tc-radius-sm); border-color: var(--tc-border); background: var(--tc-card); }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--tc-border); border-radius: var(--tc-radius-sm); overflow: hidden; }}
[data-testid="stImage"] img {{ border-radius: var(--tc-radius-sm); }}

/* ---------- custom HTML components ---------- */
.tc-icon {{ font-family: "Material Symbols Rounded"; font-weight: normal; font-style: normal; font-size: 20px;
  line-height: 1; display: inline-block; vertical-align: middle; -webkit-font-smoothing: antialiased;
  font-feature-settings: "liga"; user-select: none; }}
.tc-page-header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
  flex-wrap: wrap; margin-bottom: 8px; }}
.tc-eyebrow {{ font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--tc-primary); margin-bottom: 4px; }}
.tc-title {{ font-size: 1.75rem; font-weight: 600; line-height: 1.3; color: var(--tc-text); margin: 0; padding: 0 !important; }}
.tc-subtitle {{ font-size: 1rem; color: var(--tc-text-muted); margin-top: 4px; max-width: 70ch; line-height: 1.5; }}
.tc-chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 999px;
  font-size: 0.82rem; font-weight: 600; white-space: nowrap; border: 1px solid transparent; }}
.tc-chip .tc-icon {{ font-size: 16px; }}
.tc-chip-info {{ background: var(--tc-primary-soft); color: var(--tc-primary); border-color: #BAE6FD; }}
.tc-chip-success {{ background: var(--tc-success-soft); color: var(--tc-success); border-color: #A7F3D0; }}
.tc-chip-warning {{ background: var(--tc-warning-soft); color: var(--tc-warning); border-color: #FDE68A; }}
.tc-chip-danger {{ background: var(--tc-danger-soft); color: var(--tc-danger); border-color: #FECACA; }}
.tc-chip-neutral {{ background: var(--tc-surface); color: var(--tc-text-muted); border-color: var(--tc-border); }}

.tc-hero {{ background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%); border-radius: 16px; padding: 36px 40px;
  color: #FFFFFF; margin-bottom: 16px; }}
.tc-hero h1 {{ color: #FFFFFF !important; font-size: 2.1rem; font-weight: 700; margin: 0 0 8px 0; padding: 0; }}
.tc-hero p {{ color: #CBD5E1; font-size: 1.05rem; max-width: 68ch; margin: 0 0 6px 0; line-height: 1.55; }}
.tc-hero .tc-chip {{ margin-top: 14px; margin-right: 6px; background: rgba(56,189,248,.12); color: #BAE6FD;
  border-color: rgba(56,189,248,.35); }}

.tc-card {{ background: var(--tc-card); border: 1px solid var(--tc-border); border-radius: var(--tc-radius);
  padding: 20px 22px; box-shadow: var(--tc-shadow); height: 100%; }}
.tc-card-title {{ font-size: 0.95rem; font-weight: 600; color: var(--tc-text); margin-bottom: 6px;
  display: flex; align-items: center; gap: 8px; }}
.tc-card-title .tc-icon {{ color: var(--tc-primary); }}
.tc-card-body {{ font-size: 0.9rem; color: var(--tc-text-muted); line-height: 1.5; }}
.tc-kpi-label {{ font-size: 0.82rem; font-weight: 500; color: var(--tc-text-muted); }}
.tc-kpi-value {{ font-family: var(--tc-mono); font-size: 2rem; font-weight: 500; color: var(--tc-text); line-height: 1.25; margin: 4px 0; }}
.tc-kpi-sub {{ font-size: 0.8rem; color: var(--tc-text-subtle); }}
.tc-step-num {{ width: 28px; height: 28px; border-radius: 999px; background: var(--tc-primary-soft); color: var(--tc-primary);
  font-family: var(--tc-mono); font-size: 0.85rem; font-weight: 600; display: inline-flex; align-items: center;
  justify-content: center; margin-bottom: 10px; }}
.tc-cat {{ display: flex; gap: 12px; align-items: baseline; padding: 10px 0; border-bottom: 1px solid var(--tc-border); }}
.tc-cat:last-child {{ border-bottom: none; }}
.tc-cat-id {{ font-family: var(--tc-mono); font-weight: 600; color: var(--tc-primary); min-width: 20px; }}
.tc-cat-name {{ font-weight: 600; color: var(--tc-text); }}
.tc-section-title {{ font-size: 1.15rem; font-weight: 600; color: var(--tc-text); margin: 8px 0 4px 0; }}

.tc-conf-track {{ position: relative; height: 10px; background: var(--tc-surface); border-radius: 999px;
  border: 1px solid var(--tc-border); margin: 10px 0 6px 0; }}
.tc-conf-fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; background: var(--tc-primary); }}
.tc-conf-tick {{ position: absolute; top: -5px; bottom: -5px; width: 2px; background: var(--tc-text); }}
.tc-conf-scale {{ position: relative; height: 16px; font-size: 0.72rem; color: var(--tc-text-subtle); font-family: var(--tc-mono); }}
.tc-conf-scale span {{ position: absolute; transform: translateX(-50%); white-space: nowrap; }}
.tc-decision {{ display: flex; flex-direction: column; gap: 10px; padding-bottom: 8px; }}

.tc-clamp {{ display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  overflow-wrap: anywhere; color: var(--tc-text); font-size: 0.95rem; line-height: 1.5; }}
.tc-clamp-mono {{ font-family: var(--tc-mono); font-size: 0.85rem; color: var(--tc-text-muted); }}
.tc-label {{ font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
  color: var(--tc-text-subtle); margin: 10px 0 4px 0; }}
.tc-empty {{ text-align: center; padding: 48px 24px; }}
.tc-empty .tc-icon {{ font-size: 44px; color: var(--tc-text-subtle); }}
.tc-empty-title {{ font-size: 1.1rem; font-weight: 600; color: var(--tc-text); margin-top: 10px; }}
.tc-empty-body {{ color: var(--tc-text-muted); margin-top: 4px; }}
.tc-footer {{ margin-top: 32px; padding-top: 16px; border-top: 1px solid var(--tc-border); font-size: 0.8rem;
  color: var(--tc-text-subtle); }}
.tc-preview-empty {{ height: 260px; border: 1.5px dashed var(--tc-border-strong); border-radius: var(--tc-radius-sm);
  background: var(--tc-surface); display: flex; flex-direction: column; align-items: center; justify-content: center;
  color: var(--tc-text-subtle); gap: 8px; font-size: 0.9rem; }}
.tc-preview-empty .tc-icon {{ font-size: 36px; }}

@media (prefers-reduced-motion: reduce) {{
  * {{ transition: none !important; animation: none !important; }}
}}
</style>
"""


def inject():
    """Apply the stylesheet. Call once, right after st.set_page_config."""
    st.markdown(_css(), unsafe_allow_html=True)


# --------------------------------------------------
# HTML HELPERS (all text escaped)
# --------------------------------------------------

def icon(name):
    """Material Symbols icon (font bundled with Streamlit, works offline). Decorative."""
    return f'<span class="tc-icon" aria-hidden="true">{escape(name)}</span>'


def chip(text, kind="neutral", icon_name=None):
    prefix = icon(icon_name) if icon_name else ""
    return f'<span class="tc-chip tc-chip-{kind}">{prefix}{escape(text)}</span>'


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def page_header(eyebrow, title, subtitle=None, chips_html=""):
    sub = f'<div class="tc-subtitle">{escape(subtitle)}</div>' if subtitle else ""
    html(
        f'<div class="tc-page-header"><div><div class="tc-eyebrow">{escape(eyebrow)}</div>'
        f'<h1 class="tc-title">{escape(title)}</h1>{sub}</div><div>{chips_html}</div></div>'
    )


def card(title, body, icon_name=None):
    head = (icon(icon_name) if icon_name else "") + escape(title)
    return (f'<div class="tc-card"><div class="tc-card-title">{head}</div>'
            f'<div class="tc-card-body">{escape(body)}</div></div>')


def kpi(label, value, sub=""):
    return (f'<div class="tc-card"><div class="tc-kpi-label">{escape(label)}</div>'
            f'<div class="tc-kpi-value">{escape(value)}</div><div class="tc-kpi-sub">{escape(sub)}</div></div>')


def section_title(text):
    html(f'<div class="tc-section-title">{escape(text)}</div>')


def empty_state(icon_name, title, body):
    html(f'<div class="tc-card tc-empty">{icon(icon_name)}<div class="tc-empty-title">{escape(title)}</div>'
         f'<div class="tc-empty-body">{escape(body)}</div></div>')


def confidence_bar(confidence_percent, threshold_percent):
    """Top-class confidence with a marker at the review threshold (applies to the top class only)."""
    fill = max(0.0, min(100.0, confidence_percent))
    return (
        f'<div class="tc-conf-track" role="img" aria-label="Top-class confidence {fill:.2f} percent; '
        f'review threshold {threshold_percent:.0f} percent">'
        f'<div class="tc-conf-fill" style="width:{fill:.2f}%"></div>'
        f'<div class="tc-conf-tick" style="left:calc({threshold_percent:.0f}% - 1px)"></div></div>'
        f'<div class="tc-conf-scale"><span style="left:0;transform:none">0%</span>'
        f'<span style="right:0;transform:none">{threshold_percent:.0f}% review threshold &#9650;</span></div>'
    )


def clamped_text(label, text, mono=False):
    cls = "tc-clamp tc-clamp-mono" if mono else "tc-clamp"
    return f'<div class="tc-label">{escape(label)}</div><div class="{cls}">{escape(text)}</div>'


# --------------------------------------------------
# PLOTLY STYLING
# --------------------------------------------------

def style_figure(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_SANS, size=13, color=COLORS["text_muted"]),
        margin=dict(l=8, r=16, t=48, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font_family=FONT_SANS),
        bargap=0.25,
    )
    if fig.layout.title.text:
        fig.update_layout(title_font=dict(size=15, color=COLORS["text"]))
    fig.update_xaxes(title_text=None, showgrid=False, linecolor=COLORS["border_strong"], tickfont=dict(color=COLORS["text_muted"]))
    fig.update_yaxes(gridcolor=COLORS["border"], zeroline=False, tickfont=dict(color=COLORS["text_muted"]))
    return fig
