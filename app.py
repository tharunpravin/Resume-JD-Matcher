"""
app.py
------
Resume-JD Matcher — Streamlit Application

Run with:
    streamlit run app.py

Architecture:
    - Sidebar: file uploaders, JD input, controls
    - Main area: match results, skill pills, entity viewer, bias check, export
    - Session state: persists results between button clicks
    - Resource caching: NLP models loaded once per session
"""

import io
import sys
from pathlib import Path

import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Resume-JD Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/yourusername/resume-jd-matcher",
        "Report a bug": "https://github.com/yourusername/resume-jd-matcher/issues",
        "About": "Resume-JD Matcher — NLP-powered resume screening tool using sentence embeddings.",
    },
)

# ── Path setup ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ══════════════════════════════════════════════════
   DESIGN SYSTEM — CSS Variables
══════════════════════════════════════════════════ */
:root {
    --accent-purple:     #6C5CE7;
    --accent-purple-lt:  #E6E1FA;
    --accent-purple-mid: #5B3FD1;
    --accent-teal:       #00D4B8;
    --accent-teal-lt:    #C8FFF8;
    --pill-green-bg:     #B8F2D8;
    --pill-green-text:   #1B7A4E;
    --pill-purple-bg:    #E6E1FA;
    --pill-purple-text:  #5B3FD1;
    --pill-red-bg:       #FFE0E0;
    --pill-red-text:     #991b1b;
    --pill-blue-bg:      #E0F2FE;
    --pill-blue-text:    #075985;
    --card-radius:       16px;
    --card-shadow:       0 2px 12px rgba(0,0,0,0.06);
    --card-shadow-hover: 0 6px 24px rgba(108,92,231,0.12);
    --rail-bg:           #1E1B3A;
    --rail-width:        140px;
    --bg-main:           #FFFFFF;
    --bg-secondary:      #F7F6FB;
    --text-primary:      #1A1A2E;
    --text-secondary:    #64748b;
    --border-soft:       rgba(108,92,231,0.12);
}

/* ── Base & Typography ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, p, span, div {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ── Main area background ── */
[data-testid="stAppViewContainer"] > .main {
    background: var(--bg-main);
}
[data-testid="stMain"] {
    background: var(--bg-main);
}

/* ══════════════════════════════════════════════════
   ICON RAIL SIDEBAR
══════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: var(--rail-bg) !important;
    min-width: var(--rail-width) !important;
    max-width: var(--rail-width) !important;
    width: var(--rail-width) !important;
    border-right: none !important;
    padding: 0 !important;
    box-shadow: 4px 0 20px rgba(0,0,0,0.15);
}
[data-testid="stSidebar"] > div:first-child {
    padding: 0 !important;
    width: var(--rail-width) !important;
}
[data-testid="stSidebar"] * {
    color: #a9a8c3 !important;
    font-size: 0.7rem !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    color: #e0deff !important;
    font-size: 0.65rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600 !important;
}
/* hide sidebar scrollbar chrome */
[data-testid="stSidebar"]::-webkit-scrollbar { display: none; }
[data-testid="stSidebarContent"]::-webkit-scrollbar { display: none; }

/* Sidebar collapse button */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {
    color: var(--accent-purple) !important;
}

/* Sidebar dividers */
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.06) !important;
    margin: 6px 0 !important;
}

/* Premium Drag and Drop Dropzone styling */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--accent-purple) !important;
    border-radius: var(--card-radius) !important;
    background-color: var(--bg-secondary) !important;
    padding: 24px 20px !important;
    transition: all 0.2s ease !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-purple-mid) !important;
    background-color: var(--accent-purple-lt) !important;
}
[data-testid="stFileUploaderDropzone"] {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
}

/* Sidebar text areas and inputs */
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] input {
    font-size: 0.75rem !important;
    border-radius: 8px !important;
    border-color: rgba(108,92,231,0.2) !important;
    background: rgba(255,255,255,0.05) !important;
    color: #e0deff !important;
}

/* Sidebar selectboxes */
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.06) !important;
    border-radius: 8px !important;
    border-color: rgba(108,92,231,0.2) !important;
    font-size: 0.72rem !important;
    color: #e0deff !important;
}

/* Sidebar sliders */
[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding: 2px 4px !important;
}

/* Icon rail monogram badge  */
.rail-logo {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    background: var(--accent-purple);
    border-radius: 12px;
    font-size: 1.1rem;
    font-weight: 800;
    color: white !important;
    margin: 16px auto 8px;
    letter-spacing: -1px;
    box-shadow: 0 4px 12px rgba(108,92,231,0.4);
    font-family: 'Inter', sans-serif !important;
}

/* Icon rail nav item */
.rail-nav {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 10px 4px;
    margin: 3px 8px;
    border-radius: 12px;
    cursor: pointer;
    transition: all 0.15s ease;
    gap: 4px;
}
.rail-nav:hover {
    background: rgba(108,92,231,0.15);
}
.rail-nav.active {
    background: var(--accent-purple);
    box-shadow: 0 4px 12px rgba(108,92,231,0.35);
}
.rail-nav .icon { font-size: 1.2rem; line-height: 1; }
.rail-nav .label {
    font-size: 0.5rem !important;
    font-weight: 600 !important;
    color: #a9a8c3 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    text-align: center;
}
.rail-nav.active .label { color: rgba(255,255,255,0.85) !important; }

/* Sidebar primary buttons */
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--accent-purple) !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 10px 4px !important;
    color: white !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 4px 12px rgba(108,92,231,0.35) !important;
    width: 90% !important;
    margin: 4px auto !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(108,92,231,0.45) !important;
}
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]) {
    background: transparent !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 10px 4px !important;
    color: #a9a8c3 !important;
    transition: all 0.15s ease !important;
    width: 90% !important;
    margin: 4px auto !important;
}
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]):hover {
    background: rgba(108,92,231,0.15) !important;
    color: white !important;
}

/* Sidebar button text (p) inside buttons */
[data-testid="stSidebar"] .stButton > button p {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}

/* ══════════════════════════════════════════════════
   MAIN CONTENT CARDS
══════════════════════════════════════════════════ */
.rw-card {
    background: white;
    border-radius: var(--card-radius);
    padding: 28px 32px;
    box-shadow: var(--card-shadow);
    border: 1px solid rgba(108,92,231,0.07);
    transition: box-shadow 0.15s ease;
    margin-bottom: 20px;
}
.rw-card:hover {
    box-shadow: var(--card-shadow-hover);
}
.rw-card-secondary {
    background: var(--bg-secondary);
    border-radius: var(--card-radius);
    padding: 28px 32px;
    box-shadow: var(--card-shadow);
    border: 1px solid rgba(108,92,231,0.07);
    margin-bottom: 20px;
}

/* Metric cards */
.metric-card {
    background: white;
    border-radius: var(--card-radius);
    padding: 20px;
    box-shadow: var(--card-shadow);
    border: 1px solid rgba(108,92,231,0.07);
    text-align: center;
    transition: all 0.15s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--card-shadow-hover);
}

/* Score eyebrow label */
.score-eyebrow {
    font-size: 0.65rem;
    font-weight: 700;
    color: var(--accent-purple);
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 4px;
}

/* Verdict badges */
.verdict-excellent { color: #1B7A4E; font-weight: 700; font-size: 1.05rem; }
.verdict-good      { color: #d97706; font-weight: 700; font-size: 1.05rem; }
.verdict-needs     { color: #dc2626; font-weight: 700; font-size: 1.05rem; }

/* Ghost button */
.ghost-btn {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 14px;
    border: 1.5px solid var(--accent-purple);
    border-radius: 999px;
    color: var(--accent-purple) !important;
    font-size: 0.75rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
    text-decoration: none;
    white-space: nowrap;
}
.ghost-btn:hover {
    background: var(--accent-purple-lt);
}

/* ══════════════════════════════════════════════════
   SKILL PILLS
══════════════════════════════════════════════════ */
.skill-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 3px 4px;
    line-height: 1.5;
    white-space: nowrap;
    transition: all 0.15s ease;
}
.pill-matched {
    background: var(--pill-green-bg);
    color: var(--pill-green-text);
    border: none;
}
.pill-matched:hover { opacity: 0.8; }
.pill-missing {
    background: var(--pill-red-bg);
    color: var(--pill-red-text);
    border: none;
}
.pill-extra {
    background: var(--pill-blue-bg);
    color: var(--pill-blue-text);
    border: none;
}

/* Inline text highlight pills */
.pill-inline-green {
    background: var(--pill-green-bg);
    color: var(--pill-green-text);
    padding: 2px 10px;
    border-radius: 999px;
    font-weight: 500;
    white-space: nowrap;
}
.pill-inline-purple {
    background: var(--pill-purple-bg);
    color: var(--pill-purple-text);
    padding: 2px 10px;
    border-radius: 999px;
    font-weight: 500;
    white-space: nowrap;
}

/* ══════════════════════════════════════════════════
   KEYWORD TABLE
══════════════════════════════════════════════════ */
.kw-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}
.kw-table th {
    text-align: left;
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-secondary);
    padding: 8px 12px;
    border-bottom: 2px solid rgba(108,92,231,0.1);
}
.kw-table td {
    padding: 10px 12px;
    border-bottom: 1px solid rgba(108,92,231,0.06);
    color: var(--text-primary);
    vertical-align: middle;
}
.kw-table tr:hover td { background: var(--accent-purple-lt); }
.kw-table tr:last-child td { border-bottom: none; }
.kw-star { color: #f59e0b; font-size: 0.9rem; }
.kw-circle { color: #cbd5e1; font-size: 0.9rem; }

/* ══════════════════════════════════════════════════
   PILL TABS (st.tabs restyled)
══════════════════════════════════════════════════ */
/* Make st.tabs look like pill toggle */
[data-testid="stTabs"] > div:first-child {
    border-bottom: none !important;
    gap: 6px !important;
    background: var(--bg-secondary) !important;
    padding: 5px !important;
    border-radius: 999px !important;
    width: fit-content !important;
}
[data-testid="stTabs"] > div:first-child > button {
    border: none !important;
    background: transparent !important;
    border-radius: 999px !important;
    padding: 6px 18px !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    transition: all 0.15s ease !important;
    white-space: nowrap !important;
}
[data-testid="stTabs"] > div:first-child > button[aria-selected="true"] {
    background: var(--accent-purple) !important;
    color: white !important;
    box-shadow: 0 2px 8px rgba(108,92,231,0.3) !important;
}
[data-testid="stTabs"] > div:first-child > button:hover:not([aria-selected="true"]) {
    background: var(--accent-purple-lt) !important;
    color: var(--accent-purple) !important;
}
/* tab panel padding */
[data-testid="stTabsContent"] { padding-top: 20px !important; }

/* ══════════════════════════════════════════════════
   SECTION HEADERS
══════════════════════════════════════════════════ */
.section-header {
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 14px;
    padding-bottom: 0;
    border-bottom: none;
    display: flex;
    align-items: center;
    gap: 6px;
}

/* ── Score color classes ── */
.score-high { color: var(--pill-green-text); }
.score-mid  { color: #d97706; }
.score-low  { color: #dc2626; }

/* ── Highlighted resume text box ── */
.resume-text-box {
    background: white;
    border-radius: var(--card-radius);
    padding: 20px 24px;
    font-size: 0.85rem;
    line-height: 1.85;
    color: var(--text-primary);
    max-height: 520px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
    box-shadow: var(--card-shadow);
    border: 1px solid rgba(108,92,231,0.07);
    font-family: 'Inter', monospace;
}

/* ── Bias check flag banner ── */
.flag-banner-warn {
    background: #fef3c7;
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 12px 16px;
    color: #92400e;
    font-size: 0.9rem;
    margin-bottom: 12px;
}
.flag-banner-ok {
    background: #f0fdf4;
    border-left: 4px solid #22c55e;
    border-radius: 10px;
    padding: 12px 16px;
    color: #15803d;
    font-size: 0.9rem;
    margin-bottom: 12px;
}

/* ── Changes diff row ── */
.change-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 16px;
    border-radius: 10px;
    background: white;
    margin-bottom: 8px;
    box-shadow: var(--card-shadow);
    border: 1px solid rgba(108,92,231,0.07);
    transition: all 0.15s ease;
}
.change-row:hover {
    box-shadow: var(--card-shadow-hover);
    border-color: rgba(108,92,231,0.2);
}
.change-plus {
    width: 28px; height: 28px;
    background: var(--pill-green-bg);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; color: var(--pill-green-text);
    font-size: 1rem; flex-shrink: 0;
}
.change-text { color: var(--text-primary); font-size: 0.88rem; font-weight: 500; }
.change-cat  { color: var(--text-secondary); font-size: 0.72rem; margin-top: 1px; }

/* ── Main tab strip (existing 4 tabs) ── */
/* Keep existing look but apply pill style */

/* ── Global Buttons ── */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 9px 20px !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(108,92,231,0.25) !important;
}

/* ── Entity badge ── */
.entity-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin: 2px 3px;
    letter-spacing: 0.03em;
}
.badge-ORG     { background: var(--accent-purple-lt); color: #5b21b6; }
.badge-DATE    { background: var(--pill-blue-bg);     color: #0369a1; }
.badge-GPE     { background: #fef9c3; color: #713f12; }
.badge-PERSON  { background: #fce7f3; color: #9d174d; }
.badge-PRODUCT { background: var(--pill-green-bg);   color: #14532d; }
.badge-default { background: #f1f5f9; color: #475569; }

/* ── Divider ── */
hr { border-color: rgba(108,92,231,0.08) !important; }

/* ── Streamlit metric cards ── */
[data-testid="stMetric"] {
    background: white;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: var(--card-shadow);
    border: 1px solid rgba(108,92,231,0.07);
}
[data-testid="stMetricLabel"] { font-size: 0.72rem !important; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-secondary) !important; }
[data-testid="stMetricValue"] { font-size: 1.5rem !important; font-weight: 700 !important; color: var(--text-primary) !important; }

/* ── Status/spinner styling ── */
[data-testid="stStatusWidget"] {
    border-radius: var(--card-radius) !important;
    border: 1px solid rgba(108,92,231,0.15) !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    border: 1px solid rgba(108,92,231,0.1) !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}
[data-testid="stExpanderToggleIcon"] { color: var(--accent-purple) !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Model Loading (cached) ─────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading NLP models… (first run only)")
def load_nlp_models():
    try:
        import spacy
        from src.entity_extractor import load_skills_taxonomy, build_phrase_matcher
        from src.embedder import load_model as load_st_model
    except ImportError as e:
        st.error(f"Missing dependency: {e}\n\nPlease install requirements by running:\n`pip install -r requirements.txt`")
        st.stop()

    # spaCy — try sm first, fall back gracefully
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        st.error(
            "spaCy model not found.\n\nPlease install it by running:\n`python -m spacy download en_core_web_sm`"
        )
        st.stop()

    # Sentence transformer
    st_model = load_st_model("all-MiniLM-L6-v2")

    # Skills taxonomy + PhraseMatcher
    taxonomy = load_skills_taxonomy()
    phrase_matcher = build_phrase_matcher(nlp, taxonomy)

    return nlp, st_model, phrase_matcher


# ── Helpers ────────────────────────────────────────────────────────────────

def render_skill_pills(skills, pill_class: str) -> str:
    """Render a list of skill strings as HTML pill badges."""
    if not skills:
        return "<em style='color:#94a3b8;font-size:0.85rem;'>None found</em>"
    return " ".join(
        f'<span class="skill-pill {pill_class}">{s}</span>' for s in sorted(skills)
    )


def render_entity_badges(entities: dict) -> str:
    """Render NER entities as colored HTML badge tags."""
    if not entities:
        return "<em style='color:#94a3b8;'>No entities detected</em>"
    html = []
    for label, items in sorted(entities.items()):
        css_cls = f"badge-{label}" if label in {"ORG","DATE","GPE","PERSON","PRODUCT"} else "badge-default"
        for item in items[:20]:  # cap display at 20 per category
            html.append(
                f'<span class="entity-badge {css_cls}">'
                f'{label}: {item}</span>'
            )
    return " ".join(html)


def score_color_class(score: float) -> str:
    if score >= 65:
        return "score-high"
    elif score >= 40:
        return "score-mid"
    return "score-low"


def make_gauge_chart(score: float):
    """Build a Plotly gauge chart with teal arc + grey track, Resume Worded style."""
    import plotly.graph_objects as go

    # Gauge ring colors
    teal     = "#00D4B8"
    grey_bg  = "#F0EFF8"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={
                "suffix": "%",
                "font": {"size": 52, "color": "#1A1A2E", "family": "Inter"},
                "valueformat": ".0f",
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "visible": False,   # no ticks, no labels
                },
                "bar":      {"color": teal, "thickness": 0.34},
                "bgcolor":  grey_bg,
                "borderwidth": 0,
                "steps":    [],          # no colour-band steps
                "threshold": {
                    "line":      {"color": teal, "width": 0},
                    "thickness": 0,
                    "value":     score,
                },
            },
            domain={"x": [0, 1], "y": [0, 1]},
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font={"family": "Inter"},
    )
    return fig


def make_radar_chart(category_match: dict):
    """Build a Plotly Radar chart for skill categories."""
    import plotly.graph_objects as go
    categories = []
    match_pcts = []
    
    for cat, stats in category_match.items():
        if stats["total"] > 0:
            categories.append(cat.replace("_", " ").title())
            match_pcts.append((stats["matched"] / stats["total"]) * 100)
            
    if not categories:
        return None
        
    categories.append(categories[0])
    match_pcts.append(match_pcts[0])
    
    fig = go.Figure(data=go.Scatterpolar(
        r=match_pcts,
        theta=categories,
        fill='toself',
        marker_color='#6366f1'
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100])
        ),
        showlegend=False,
        height=350,
        margin=dict(l=40, r=40, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter"},
    )
    return fig


def make_section_score_chart(section_scores: dict):
    """Horizontal bar chart of per-section similarity scores."""
    import plotly.graph_objects as go

    if not section_scores:
        return None

    labels = [k.capitalize() for k in section_scores.keys()]
    values = list(section_scores.values())
    colors = ["#16a34a" if v >= 65 else "#d97706" if v >= 40 else "#dc2626" for v in values]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 110], title="Similarity Score (%)", showgrid=True, gridcolor="#f1f5f9"),
        yaxis=dict(title=""),
        height=max(200, len(labels) * 55),
        margin=dict(l=10, r=40, t=20, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font={"family": "Inter", "color": "#334155"},
    )
    return fig


def make_bias_chart(bias_df):
    """Bar chart of bias check variant scores."""
    import plotly.graph_objects as go

    labels  = bias_df["label"].tolist()
    scores  = bias_df["score"].tolist()
    cats    = bias_df["category"].tolist()

    palette = {
        "baseline":   "#6366f1",
        "name":       "#f59e0b",
        "pronoun":    "#10b981",
        "university": "#3b82f6",
        "gap":        "#ec4899",
    }
    colors = [palette.get(c, "#94a3b8") for c in cats]

    baseline_score = scores[labels.index("baseline")] if "baseline" in labels else None

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=scores,
            marker_color=colors,
            text=[f"{s:.1f}%" for s in scores],
            textposition="outside",
        )
    )
    if baseline_score is not None:
        fig.add_hline(y=baseline_score, line_dash="dash", line_color="#475569", annotation_text="Baseline")
    fig.update_layout(
        yaxis=dict(range=[0, 110], title="Match Score (%)", showgrid=True, gridcolor="#f1f5f9"),
        xaxis=dict(tickangle=-35, tickfont=dict(size=10)),
        height=420,
        margin=dict(l=10, r=10, t=30, b=120),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font={"family": "Inter", "color": "#334155"},
    )
    return fig


# ── Session State Initialization ───────────────────────────────────────────

def init_session():
    defaults = {
        "match_result":  None,
        "bias_result":   None,
        "resume_text":   None,
        "jd_text":       None,
        "analyzed":      False,
        "bias_run":      False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_session():
    keys_to_clear = ["match_result", "bias_result", "resume_text",
                     "jd_text", "analyzed", "bias_run"]
    for k in keys_to_clear:
        st.session_state[k] = None if k != "analyzed" else False
    st.session_state["bias_run"] = False


# ── Sidebar ────────────────────────────────────────────────────────────────

def render_sidebar():
    """Render sidebar icon-rail controls and return inputs."""

    with st.sidebar:
        # ── Logo monogram badge ──
        st.markdown(
            """
            <div class="rail-logo">RJ</div>
            <div style="text-align:center;margin-bottom:10px;">
                <div style="font-size:0.45rem;color:#6a689a;text-transform:uppercase;
                            letter-spacing:0.1em;font-weight:600;">Matcher</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Analyze CTA ──
        clicked_analyze = st.button(
            "🔍 ANALYZE", use_container_width=True, type="primary", key="btn_analyze", help="Run semantic match analysis"
        )
        if st.button("🔄 RESET", use_container_width=True, key="btn_reset", help="Clear all inputs and results"):
            reset_session()
            st.rerun()

    return clicked_analyze


def render_input_wizard():
    """Render the single-column centered step-based input wizard."""
    # Step 1: Add job description
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:12px; margin-top: 10px; margin-bottom:16px;">
            <div style="background-color:#6C5CE7; color:white; border-radius:50%; width:32px; height:32px; display:flex; align-items:center; justify-content:center; font-weight:bold; font-size:1.1rem; flex-shrink:0;">1</div>
            <h3 style="margin:0; font-size:1.3rem; font-weight:600; color:#1A1A2E;">Add your job description</h3>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Pill-toggle using st.radio (restyled) or st.tabs
    # st.tabs fits the design patterns beautifully as it has already been restyled to rounded pill triggers
    tab_manual, tab_file = st.tabs(["✍️ Enter manually", "📁 Upload a file"])
    jd_file = None
    jd_paste = ""
    with tab_manual:
        jd_paste = st.text_area(
            "Job Description Text",
            height=160,
            placeholder="Paste the job description here…",
            key="jd_text_area",
            label_visibility="collapsed"
        )
    with tab_file:
        jd_file = st.file_uploader(
            "Upload JD File",
            type=["txt", "pdf"],
            key="jd_uploader",
            label_visibility="collapsed"
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    # Step 2: Upload your resume
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:16px;">
            <div style="background-color:#6C5CE7; color:white; border-radius:50%; width:32px; height:32px; display:flex; align-items:center; justify-content:center; font-weight:bold; font-size:1.1rem; flex-shrink:0;">2</div>
            <h3 style="margin:0; font-size:1.3rem; font-weight:600; color:#1A1A2E;">Upload your resume</h3>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    resume_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx", "txt"],
        help="Supported: PDF, DOCX, TXT",
        key="resume_uploader",
        label_visibility="collapsed"
    )
    st.caption("<div style='color: #64748b; font-size: 0.78rem; margin-top: -8px;'>Supported: .pdf, .docx, .txt · Max 1 resume · 2 MB limit</div>", unsafe_allow_html=True)
    
    st.markdown("<br/>", unsafe_allow_html=True)
    
    # Full-width primary CTA button
    clicked_analyze = st.button(
        "Analyze Match 🚀",
        use_container_width=True,
        type="primary",
        key="btn_analyze_wizard"
    )
    
    return resume_file, jd_file, jd_paste, clicked_analyze


def render_advanced_settings(expanded: bool):
    """Render collapsible Advanced Settings and Sample data."""
    with st.expander("⚙️ Advanced Settings & Sample Data", expanded=expanded):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            threshold = st.slider(
                "Match threshold (%)",
                min_value=30, max_value=90, value=60, step=5,
                help="Scores at or above this value are flagged as 'Strong Match'.",
                key="threshold_slider",
            )
            bias_threshold = st.slider(
                "Bias threshold (%)",
                min_value=1, max_value=15, value=3, step=1,
                help="Bias check variance above this value is flagged as a concern.",
                key="bias_threshold_slider",
            )
        with col2:
            st.markdown("#### 💡 Or Quick Load Sample Data")
            sample_resumes = ["None"] + sorted([f.name for f in (ROOT / "data" / "sample_resumes").glob("*.*") if f.is_file()])
            sample_jds = ["None"] + sorted([f.name for f in (ROOT / "data" / "sample_jds").glob("*.*") if f.is_file()])
            
            sel_resume = st.selectbox("Sample Resume", sample_resumes, key="sel_resume")
            sel_jd = st.selectbox("Sample JD", sample_jds, key="sel_jd")
            
            clicked_load_sample = st.button("Load Sample Data", use_container_width=True, key="btn_load_sample_wizard")
            
    return threshold, bias_threshold, sel_resume, sel_jd, clicked_load_sample


# ── Main Results Area ──────────────────────────────────────────────────────

def render_hero():
    """Render hero banner when no analysis has been run yet."""
    st.markdown(
        """
        <div style="text-align:center;padding:60px 20px 40px 20px;">
            <div style="font-size:3.5rem;margin-bottom:16px;">🎯</div>
            <h1 style="font-size:2.2rem;font-weight:700;color:#1e293b;margin-bottom:8px;
                        letter-spacing:-0.5px;">
                Resume-JD Matcher
            </h1>
            <p style="font-size:1.1rem;color:#64748b;max-width:560px;margin:0 auto 24px;">
                Upload your resume and paste a job description to get an instant
                <b>AI-powered match score</b>, gap analysis, and fairness check.
            </p>
            <div style="display:flex;gap:12px;justify-content:center;flex-wrap:wrap;margin-top:8px;">
                <span style="background:#ede9fe;color:#5b21b6;padding:6px 14px;border-radius:999px;
                              font-size:0.82rem;font-weight:600;">
                    ✦ Sentence Embeddings
                </span>
                <span style="background:#dcfce7;color:#15803d;padding:6px 14px;border-radius:999px;
                              font-size:0.82rem;font-weight:600;">
                    ✦ Skill Gap Analysis
                </span>
                <span style="background:#fef3c7;color:#92400e;padding:6px 14px;border-radius:999px;
                              font-size:0.82rem;font-weight:600;">
                    ✦ Bias Smoke-Test
                </span>
                <span style="background:#e0f2fe;color:#075985;padding:6px 14px;border-radius:999px;
                              font-size:0.82rem;font-weight:600;">
                    ✦ Export Reports
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Architecture overview
    with st.expander("📐 How it works", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                """
                **Pipeline overview:**
                1. **Extract** — Parse PDF/DOCX/TXT resume & JD
                2. **Clean** — Normalize whitespace, detect sections
                3. **Extract skills** — spaCy PhraseMatcher against 500+ skill taxonomy
                4. **Embed** — Generate semantic embeddings (`all-MiniLM-L6-v2`)
                5. **Score** — Cosine similarity → overall match %
                6. **Gap analysis** — Matched / missing / extra skills
                7. **Bias check** — Swap identity signals, compare scores
                """
            )
        with col2:
            st.markdown(
                """
                **Tech stack:**
                - 🐍 Python 3.10+
                - 🔤 spaCy `en_core_web_sm` (NER + PhraseMatcher)
                - 🤗 `sentence-transformers` (`all-MiniLM-L6-v2`)
                - 📐 `scikit-learn` cosine_similarity
                - 📊 Streamlit + Plotly
                - 📄 pdfplumber + python-docx
                """
            )


def render_dashboard_tab(result: dict, threshold: float):
    """Render the Dashboard tab with Resume Worded-style score card."""
    overall    = result["overall_score"]
    overlap    = result["skill_overlap"]
    sec_scores = result["section_scores"]

    # Verdict text tiers
    if overall >= 80:
        verdict_cls  = "verdict-excellent"
        verdict_text = "Excellent Match"
        verdict_desc = (
            "Your resume is a strong semantic match for this role. "
            "Focus on tailoring your bullet points to mirror the JD's exact phrasing "
            "and you'll stand out immediately."
        )
    elif overall >= 60:
        verdict_cls  = "verdict-good"
        verdict_text = "Good Match"
        verdict_desc = (
            "You cover most of the key requirements. "
            "Review the missing keywords below and add them to your resume "
            "where you have genuine experience to close the remaining gap."
        )
    else:
        verdict_cls  = "verdict-needs"
        verdict_text = "Needs Improvement"
        verdict_desc = (
            "There's a meaningful gap between your resume and this job description. "
            "Use the Missing Keywords tab to prioritise the most important skills to add, "
            "and consider rewriting your summary to align with this role."
        )

    # ── One-line fit summary (Task 3) ──────────────────────────────
    if overall >= 75:
        summary_icon   = "✅"
        summary_text   = "Strong match — this resume aligns well with most key requirements."
        summary_bg     = "#F0FDF4"
        summary_border = "#22C55E"
        summary_color  = "#15803D"
    elif overall >= 50:
        summary_icon   = "⚠️"
        summary_text   = "Partial match — worth a closer look, but some gaps remain."
        summary_bg     = "#FFFBEB"
        summary_border = "#F59E0B"
        summary_color  = "#92400E"
    else:
        summary_icon   = "🚨"
        summary_text   = "Significant gaps — core requirements not well covered by this resume."
        summary_bg     = "#FEF2F2"
        summary_border = "#EF4444"
        summary_color  = "#991B1B"

    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:12px;
                    background:{summary_bg}; border-left:4px solid {summary_border};
                    border-radius:10px; padding:14px 20px; margin-bottom:24px;">
            <span style="font-size:1.3rem; flex-shrink:0;">{summary_icon}</span>
            <span style="color:{summary_color}; font-size:0.97rem; font-weight:600;
                         line-height:1.4;">{summary_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Score card header ──────────────────────────────────────────
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;
                    margin-bottom:4px;">
            <div class="score-eyebrow">Relevancy Score</div>
            <span class="ghost-btn">&#10024; Show me around</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_gauge, col_verdict = st.columns([1, 1], gap="large")

    with col_gauge:
        st.plotly_chart(
            make_gauge_chart(overall),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with col_verdict:
        st.markdown(
            f"""
            <div style="display:flex;flex-direction:column;justify-content:center;
                        height:100%;padding:12px 0;">
                <div class="{verdict_cls}" style="margin-bottom:10px;font-size:1.4rem;">
                    {verdict_text}
                </div>
                <div style="color:#475569;font-size:0.9rem;line-height:1.65;">
                    {verdict_desc}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Skill Summary metrics ──────────────────────────────────────
    st.markdown('<div class="section-header">📊 Skill Summary</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("JD Skills",     overlap["jd_total"])
    m2.metric("Resume Skills", overlap["resume_total"])
    m3.metric("Matched",       len(overlap["matched"]))
    m4.metric("Skill Match",   f"{overlap['skill_match_pct']:.1f}%",
              help="Percentage of JD skills found in the resume")

    st.markdown("<br/>", unsafe_allow_html=True)

    rc1, rc2 = st.columns(2)
    with rc1:
        if sec_scores:
            st.markdown('<div class="section-header">📈 Per-Section Scores</div>', unsafe_allow_html=True)
            fig_sec = make_section_score_chart(sec_scores)
            if fig_sec:
                st.plotly_chart(fig_sec, use_container_width=True, config={"displayModeBar": False})
    with rc2:
        if "category_match" in overlap:
            st.markdown('<div class="section-header">🕸️ Match by Category</div>', unsafe_allow_html=True)
            fig_radar = make_radar_chart(overlap["category_match"])
            if fig_radar:
                st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})


def render_gaps_tab(result: dict):
    """Render the Skill Gaps tab with keyword table + right-panel text viewer."""
    from src.matcher import highlight_text
    import html as _html
    overlap = result["skill_overlap"]
    jd_text_clean     = result.get("jd_text_clean", "")
    resume_text_clean = result.get("resume_text_clean", "")

    # Compute per-skill mention counts in JD (for the keyword table)
    jd_lower = jd_text_clean.lower()
    def _count(skill: str) -> int:
        import re
        return len(re.findall(rf"\b{re.escape(skill.lower())}\b", jd_lower))

    matched_with_count = [(s, max(1, _count(s))) for s in overlap["matched"]]
    missing_with_count = [(s, max(1, _count(s))) for s in overlap["missing"]]

    # Key skill = top 30% by count
    def _key_skill_cutoff(items):
        if not items:
            return 0
        counts = sorted([c for _, c in items], reverse=True)
        top30  = max(1, int(len(counts) * 0.3))
        return counts[top30 - 1]

    matched_cutoff = _key_skill_cutoff(matched_with_count)
    missing_cutoff = _key_skill_cutoff(missing_with_count)

    def _kw_table_html(items, cutoff):
        rows = ""
        for skill, count in sorted(items, key=lambda x: -x[1]):
            star = '<span class="kw-star">&#11088;</span>' if count >= cutoff else '<span class="kw-circle">&#9711;</span>'
            pill_cls = "pill-matched" if cutoff == matched_cutoff else "pill-missing"
            rows += (
                f"<tr><td><span class='skill-pill {pill_cls}'>{skill}</span></td>"
                f"<td style='text-align:center;font-weight:600;color:#475569;'>{count}</td>"
                f"<td style='text-align:center;'>{star}</td></tr>"
            )
        return f"""
        <table class='kw-table'>
          <thead><tr>
            <th>Keyword / Skill</th><th style='text-align:center;'>Count</th>
            <th style='text-align:center;'>Key Skill</th>
          </tr></thead>
          <tbody>{rows}</tbody>
        </table>"""

    # ── Left panel: keyword tabs ──────────────────────────────────────────────
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        kw_tab_missing, kw_tab_found = st.tabs(
            [f"🔎 Missing Keywords ({len(overlap['missing'])})",
             f"✅ Found Keywords ({len(overlap['matched'])})"])

        with kw_tab_missing:
            if missing_with_count:
                st.markdown(_kw_table_html(missing_with_count, missing_cutoff),
                            unsafe_allow_html=True)
            else:
                st.success("No missing keywords! Your resume covers the JD well.")

        with kw_tab_found:
            if matched_with_count:
                st.markdown(_kw_table_html(matched_with_count, matched_cutoff),
                            unsafe_allow_html=True)
            else:
                st.info("No matched keywords found.")

        if overlap["extra"]:
            with st.expander(f"➕ Extra skills not in JD ({len(overlap['extra'])})", expanded=False):
                st.markdown(render_skill_pills(overlap["extra"], "pill-extra"),
                            unsafe_allow_html=True)

    # ── Right panel: JD / Resume / Changes ───────────────────────────────────
    with col_right:
        st.markdown(
            '<div style="background:var(--bg-secondary);border-radius:var(--card-radius);'
            'padding:24px 28px;border:1px solid rgba(108,92,231,0.07);">',
            unsafe_allow_html=True,
        )

        rp_jd, rp_resume, rp_changes = st.tabs(
            ["📄 Job Description", "📝 Your Resume", "✨ Changes"])

        with rp_jd:
            # Highlight matched skills as green inline pills.
            # html.escape() is applied to the base text FIRST so that literal
            # <, >, & characters in the JD are not interpreted as HTML.
            # The <span> tags we insert afterwards are safe.
            import re as _re
            def _highlight_jd(text: str, matched_skills: list) -> str:
                escaped = _html.escape(text)
                for skill in sorted(matched_skills, key=len, reverse=True):
                    pattern = _re.compile(
                        rf"(?i)\b{_re.escape(_html.escape(skill))}\b"
                    )
                    escaped = pattern.sub(
                        f'<span class="pill-inline-green">{_html.escape(skill)}</span>',
                        escaped,
                    )
                return escaped
            highlighted_jd = _highlight_jd(jd_text_clean, overlap["matched"])
            st.markdown(
                f'<div class="resume-text-box">{highlighted_jd}</div>',
                unsafe_allow_html=True,
            )

        with rp_resume:
            highlighted_resume = highlight_text(
                resume_text_clean, overlap["matched"], color="#B8F2D8"
            )
            st.markdown(
                f'<div class="resume-text-box">{highlighted_resume}</div>',
                unsafe_allow_html=True,
            )

        with rp_changes:
            if not overlap["missing"]:
                st.success("No changes needed — your resume covers all JD keywords!")
            else:
                st.markdown(
                    '<div style="font-size:0.78rem;color:#475569;margin-bottom:12px;">'
                    'Skills present in the JD but missing from your resume. '
                    'Add these where you have genuine experience.</div>',
                    unsafe_allow_html=True,
                )
                for skill in overlap["missing"]:
                    st.markdown(
                        f'<div class="change-row">'
                        f'  <div class="change-plus">+</div>'
                        f'  <div><div class="change-text">{skill}</div>'
                        f'  <div class="change-cat">Missing from resume</div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("</div>", unsafe_allow_html=True)

    # ── NER entities expander (preserved) ────────────────────────────────────
    st.markdown("---")
    with st.expander("🔍 View all extracted entities (NER)", expanded=False):
        ent_col1, ent_col2 = st.columns(2)
        with ent_col1:
            st.markdown("**Resume entities:**")
            st.markdown(render_entity_badges(result["resume_entities"]), unsafe_allow_html=True)
        with ent_col2:
            st.markdown("**JD entities:**")
            st.markdown(render_entity_badges(result["jd_entities"]), unsafe_allow_html=True)


def render_optimizer_prep_tab(result: dict):
    """Render the Resume Optimizer & Interview Prep tab."""
    overlap = result["skill_overlap"]
    missing = overlap["missing"]
    matched = overlap["matched"]
    
    st.markdown('<div class="section-header">💡 Resume Optimizer Tips</div>', unsafe_allow_html=True)
    if not missing:
        st.success("Great job! You have all the required skills listed in the JD.")
    else:
        st.info(f"You are missing {len(missing)} key skills. Consider adding these to your resume if you have experience with them:")
        for skill in missing[:5]:
            st.markdown(f"- **{skill}**: e.g., *'Implemented [Feature] utilizing **{skill}** to achieve [Result].'*")
            
    st.markdown("---")
    st.markdown('<div class="section-header">🎤 Interview Prep Questions</div>', unsafe_allow_html=True)
    st.write("Based on the JD's required skills, be prepared to answer questions like:")
    import random
    
    questions = []
    if matched:
        samp_match = random.sample(matched, min(3, len(matched)))
        for s in samp_match:
            questions.append(f"Can you describe a specific project where you successfully used **{s}**? What challenges did you face?")
            
    if missing:
        samp_miss = random.sample(missing, min(2, len(missing)))
        for s in samp_miss:
            questions.append(f"While your resume doesn't highlight **{s}**, how would you approach learning or applying it in this role?")
            
    if not questions:
        st.write("Not enough skills detected for tailored questions.")
    else:
        for q in questions:
            st.markdown(f"- {q}")


def render_bias_section(result: dict, bias_threshold: float, nlp, st_model, phrase_matcher):
    """Render the bias check section."""
    st.markdown("---")
    st.markdown('<div class="section-header">🔬 Bias Smoke-Test</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
                    padding:14px 18px;font-size:0.85rem;color:#475569;margin-bottom:16px;">
        <b>⚠️ Caveat:</b> This is a <em>lightweight fairness smoke-test</em>, not a formal 
        algorithmic bias audit. It generates controlled resume variants by swapping 
        identity-adjacent signals (names, pronouns, university prestige, employment gaps) 
        and checks whether scores vary significantly. A variance exceeding the threshold 
        warrants investigation — but does not constitute a definitive bias determination.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.get("bias_run"):
        if st.button("🚀 Run Bias Check", type="secondary", key="btn_bias"):
            with st.spinner("Running bias variants… (this may take 30–60 seconds)"):
                from src.bias_checker import generate_variants, run_bias_check

                variants = generate_variants(result["resume_text_clean"])
                bias_result = run_bias_check(
                    variants=variants,
                    jd_text=result["jd_text_clean"],
                    nlp=nlp,
                    st_model=st_model,
                    phrase_matcher=phrase_matcher,
                    threshold=bias_threshold,
                )
                st.session_state["bias_result"] = bias_result
                st.session_state["bias_run"] = True
                st.rerun()
    else:
        bias_result = st.session_state["bias_result"]
        if bias_result is None:
            return

        # Summary banner
        banner_cls = "flag-banner-warn" if bias_result.flagged else "flag-banner-ok"
        st.markdown(
            f'<div class="{banner_cls}">{bias_result.summary}</div>',
            unsafe_allow_html=True,
        )

        # Stats
        bc1, bc2, bc3, bc4 = st.columns(4)
        bc1.metric("Baseline Score",    f"{bias_result.baseline_score:.1f}%")
        bc2.metric("Score Variance",    f"{bias_result.variance:.1f}%",
                   delta=f"threshold {bias_result.threshold:.0f}%",
                   delta_color="inverse" if bias_result.flagged else "normal",
                   help="Maximum deviation between identity variants and baseline score")
        bc3.metric("Max Deviation",     f"{bias_result.max_diff:.1f}%")
        bc4.metric("Variants Tested",   len(bias_result.df))

        # Chart
        fig_bias = make_bias_chart(bias_result.df)
        st.plotly_chart(fig_bias, use_container_width=True, config={"displayModeBar": False})

        # Table
        with st.expander("📋 Full results table", expanded=False):
            display_df = bias_result.df.copy()
            display_df["score"] = display_df["score"].apply(
                lambda x: f"{x:.1f}%" if x == x else "N/A"
            )
            display_df.columns = ["Variant", "Category", "Score"]
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Re-run button
        if st.button("🔄 Re-run Bias Check", key="btn_bias_rerun"):
            st.session_state["bias_run"] = False
            st.rerun()


def render_export_section(result: dict):
    """Render the export buttons."""
    from src.report_generator import export_csv, export_pdf

    st.markdown("---")
    st.markdown('<div class="section-header">📥 Download Report</div>', unsafe_allow_html=True)

    bias_result = st.session_state.get("bias_result")

    col_csv, col_pdf = st.columns(2)
    with col_csv:
        csv_bytes = export_csv(result, bias_result)
        st.download_button(
            label="⬇️ Download CSV Report",
            data=csv_bytes,
            file_name="resume_jd_match_report.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_csv",
        )
    with col_pdf:
        try:
            pdf_bytes = export_pdf(result, bias_result)
            st.download_button(
                label="⬇️ Download PDF Report",
                data=bytes(pdf_bytes),
                file_name="resume_jd_match_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="dl_pdf",
            )
        except Exception as e:
            st.warning(f"PDF export failed: {e}")


# ── App Entry Point ────────────────────────────────────────────────────────

def main():
    init_session()

    # Load models (cached)
    nlp, st_model, phrase_matcher = load_nlp_models()

    # Render sidebar and capture inputs
    clicked_analyze_sidebar = render_sidebar()

    analyzed = st.session_state.get("analyzed", False)

    # Initialize parameters to pass down the line
    resume_file = None
    jd_file = None
    jd_paste = ""
    threshold = 60
    bias_threshold = 3
    clicked_analyze_wizard = False
    clicked_load_sample = False
    sel_resume = "None"
    sel_jd = "None"

    # ── Render main area ──
    if not analyzed:
        # Centered Wizard Layout in main area
        col_space1, col_content, col_space2 = st.columns([1, 6, 1])
        with col_content:
            render_hero()
            resume_file, jd_file, jd_paste, clicked_analyze_wizard = render_input_wizard()
            threshold, bias_threshold, sel_resume, sel_jd, clicked_load_sample = render_advanced_settings(expanded=False)
            
            clicked_analyze = clicked_analyze_sidebar or clicked_analyze_wizard
    else:
        # Results View (Dashboard, Skill Gaps, etc.)
        # Keep Advanced Settings expander at the top of the main results page
        threshold, bias_threshold, sel_resume, sel_jd, clicked_load_sample = render_advanced_settings(expanded=False)
        
        # Access session state variables since inputs are collapsed/not currently rendered
        resume_file = st.session_state.get("resume_uploader")
        jd_file = st.session_state.get("jd_uploader")
        jd_paste = st.session_state.get("jd_text_area", "")
        
        clicked_analyze = clicked_analyze_sidebar

    # ── Handle Analyze button ──
    if clicked_analyze or clicked_load_sample:
        if clicked_load_sample:
            if sel_resume == "None" or sel_jd == "None":
                st.error("Please select both a sample resume and a JD.")
                st.stop()
            resume_file = str(ROOT / "data" / "sample_resumes" / sel_resume)
            resume_filename = sel_resume
            jd_file = str(ROOT / "data" / "sample_jds" / sel_jd)
            jd_filename = sel_jd
            raw_jd = ""
        else:
            if resume_file is None:
                st.error("Please upload a resume file.")
                st.stop()
            raw_jd = ""
            if jd_file is None:
                raw_jd = jd_paste.strip()
                if not raw_jd:
                    st.error("Please paste a job description or upload a JD file.")
                    st.stop()
            resume_filename = resume_file.name
            jd_filename = jd_file.name if jd_file else None

        with st.status("Analyzing match...", expanded=True) as status:
            try:
                from src.extractor import extract_text
                status.write("Extracting text…")
                if clicked_load_sample or resume_file is not None:
                    raw_resume = extract_text(resume_file, resume_filename)
                if clicked_load_sample or jd_file is not None:
                    raw_jd = extract_text(jd_file, jd_filename)

                from src.matcher import analyze_match
                status.write("Detecting skills and generating embeddings…")
                result = analyze_match(raw_resume, raw_jd, nlp, st_model, phrase_matcher)
                
                status.write("Scoring match…")
                st.session_state["match_result"]  = result
                st.session_state["resume_text"]   = raw_resume
                st.session_state["jd_text"]       = raw_jd
                st.session_state["analyzed"]      = True
                st.session_state["bias_run"]      = False
                st.session_state["bias_result"]   = None
                status.update(label="Analysis complete!", state="complete", expanded=False)
                st.rerun() # rerun to render results view cleanly
            except Exception as e:
                status.update(label="Analysis failed", state="error", expanded=True)
                st.error(f"Analysis failed: {e}")
                import traceback
                st.code(traceback.format_exc())

    # ── Render main area results tabs if analyzed ──
    if analyzed:
        result = st.session_state["match_result"]
        if result:
            t_dash, t_gaps, t_prep, t_fair = st.tabs(["📊 Dashboard", "🔍 Skill Gaps", "💡 Optimizer & Prep", "⚖️ Fairness Audit"])
            
            with t_dash:
                render_dashboard_tab(result, threshold)
                render_export_section(result)
            with t_gaps:
                render_gaps_tab(result)
            with t_prep:
                render_optimizer_prep_tab(result)
            with t_fair:
                render_bias_section(result, bias_threshold, nlp, st_model, phrase_matcher)


if __name__ == "__main__":
    main()
