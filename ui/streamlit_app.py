"""Streamlit frontend for the GenAI HR Screening Assistant."""

import io
import os
import time

import pandas as pd
import requests
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="HR Screening Assistant",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.getenv("STREAMLIT_API_URL", os.getenv("API_BASE_URL", "http://localhost:8000"))

# ── Custom CSS ────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp {
    background-color: #0f1117;
    color: #e8eaf0;
}
section[data-testid="stSidebar"] {
    background-color: #13151f;
    border-right: 1px solid #2a2d3e;
}
section[data-testid="stSidebar"] * {
    color: #e8eaf0 !important;
}

/* Hide default Streamlit branding */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* Cards */
.card {
    background: #1e2130;
    border-radius: 12px;
    padding: 20px 24px;
    border: 1px solid #2a2d3e;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    margin-bottom: 16px;
}
.card-sm {
    background: #1e2130;
    border-radius: 10px;
    padding: 16px 20px;
    border: 1px solid #2a2d3e;
    box-shadow: 0 2px 12px rgba(0,0,0,0.2);
    text-align: center;
    height: 100%;
}

/* Metric cards */
.metric-value {
    font-size: 2.4rem;
    font-weight: 700;
    line-height: 1;
    margin: 8px 0 4px;
}
.metric-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8b8fa8;
    font-weight: 500;
}
.metric-sublabel {
    font-size: 0.8rem;
    color: #8b8fa8;
    margin-top: 4px;
}

/* Circular score */
.score-ring-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 12px 0;
}
.score-ring {
    width: 100px;
    height: 100px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.8rem;
    font-weight: 700;
    margin-bottom: 8px;
    box-shadow: 0 0 20px rgba(0,0,0,0.4);
}

/* Recommendation badges */
.badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.badge-strong-yes { background: rgba(0,212,170,0.15); color: #00d4aa; border: 1px solid #00d4aa; }
.badge-yes        { background: rgba(108,99,255,0.15); color: #6c63ff; border: 1px solid #6c63ff; }
.badge-maybe      { background: rgba(255,167,38,0.15); color: #ffa726; border: 1px solid #ffa726; }
.badge-no         { background: rgba(239,83,80,0.15);  color: #ef5350; border: 1px solid #ef5350; }

/* Skill chips */
.chips-wrap { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.chip {
    padding: 4px 12px;
    border-radius: 16px;
    font-size: 0.78rem;
    font-weight: 500;
}
.chip-match   { background: rgba(0,212,170,0.12); color: #00d4aa; border: 1px solid rgba(0,212,170,0.3); }
.chip-missing { background: rgba(239,83,80,0.12); color: #ef5350; border: 1px solid rgba(239,83,80,0.3); }
.chip-neutral { background: rgba(139,143,168,0.12); color: #8b8fa8; border: 1px solid rgba(139,143,168,0.3); }

/* Strength / gap lists */
.strength-item { color: #00d4aa; padding: 4px 0; font-size: 0.9rem; }
.gap-item      { color: #ef5350; padding: 4px 0; font-size: 0.9rem; }

/* Bias flags */
.bias-flag-high   { background: rgba(239,83,80,0.1);  border-left: 3px solid #ef5350; padding: 10px 14px; border-radius: 0 8px 8px 0; margin: 6px 0; }
.bias-flag-medium { background: rgba(255,167,38,0.1); border-left: 3px solid #ffa726; padding: 10px 14px; border-radius: 0 8px 8px 0; margin: 6px 0; }
.bias-flag-low    { background: rgba(108,99,255,0.1); border-left: 3px solid #6c63ff; padding: 10px 14px; border-radius: 0 8px 8px 0; margin: 6px 0; }

/* Gradient button override */
div.stButton > button {
    background: linear-gradient(135deg, #6c63ff 0%, #8b64e8 100%);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.2rem;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    transition: all 0.2s ease;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3);
    width: 100%;
}
div.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(108,99,255,0.45);
    background: linear-gradient(135deg, #7b73ff 0%, #9b74f8 100%);
}
div.stButton > button:active {
    transform: translateY(0);
}

/* Progress bar */
.progress-wrap { background: #2a2d3e; border-radius: 6px; height: 8px; overflow: hidden; margin: 8px 0; }
.progress-bar  { height: 8px; border-radius: 6px; transition: width 0.5s ease; }

/* Tabs */
button[data-baseweb="tab"] {
    background: transparent !important;
    color: #8b8fa8 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #6c63ff !important;
    border-bottom: 2px solid #6c63ff !important;
}

/* Inputs */
.stTextArea textarea, .stTextInput input {
    background: #1e2130 !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 8px !important;
    color: #e8eaf0 !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #6c63ff !important;
    box-shadow: 0 0 0 2px rgba(108,99,255,0.2) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #1e2130;
    border: 2px dashed #2a2d3e;
    border-radius: 10px;
    padding: 16px;
}
[data-testid="stFileUploader"]:hover {
    border-color: #6c63ff;
}

/* Expander */
details > summary {
    background: #1e2130 !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
    color: #e8eaf0 !important;
    font-weight: 500 !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #2a2d3e;
}

/* Select boxes */
.stSelectbox > div > div {
    background: #1e2130 !important;
    border-color: #2a2d3e !important;
    color: #e8eaf0 !important;
}

/* Divider */
hr { border-color: #2a2d3e !important; }

/* Sidebar logo */
.sidebar-logo {
    text-align: center;
    padding: 20px 0 12px;
}
.gradient-text {
    background: linear-gradient(135deg, #6c63ff, #00d4aa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 700;
    font-size: 1.4rem;
}
.sidebar-subtitle {
    color: #8b8fa8;
    font-size: 0.78rem;
    margin-top: 4px;
}

/* Architecture boxes */
.arch-box {
    background: #1e2130;
    border: 1px solid #2a2d3e;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    height: 100%;
}
.arch-icon { font-size: 2rem; margin-bottom: 8px; }
.arch-title { font-weight: 600; color: #6c63ff; margin-bottom: 4px; }
.arch-desc { font-size: 0.82rem; color: #8b8fa8; }
.tech-badge {
    display: inline-block;
    padding: 3px 10px;
    background: rgba(108,99,255,0.12);
    color: #6c63ff;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 3px;
    border: 1px solid rgba(108,99,255,0.25);
}

/* Section headers */
.section-header {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #8b8fa8;
    font-weight: 600;
    margin: 20px 0 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid #2a2d3e;
}

/* Clean/dirty status */
.status-clean  { color: #00d4aa; font-weight: 600; }
.status-flagged { color: #ffa726; font-weight: 600; }
"""

st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)


# ── Session state defaults ────────────────────────────────────────────────────
def _init_state():
    """Initialise session state keys if not already set."""
    defaults = {
        "result": None,
        "batch_results": None,
        "api_key": "",
        "include_bias": True,
        "show_parsed": False,
        "model": "gpt-4o-mini",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sidebar-logo">'
        '<div class="gradient-text">🎯 HR Screener</div>'
        '<div class="sidebar-subtitle">Powered by GPT-4o-mini + FAISS</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown('<div class="section-header">Configuration</div>', unsafe_allow_html=True)
    api_key_input = st.text_input(
        "OpenAI API Key",
        type="password",
        value=st.session_state.api_key,
        placeholder="sk-...",
        help="Your key is stored only in session memory and never logged.",
    )
    if api_key_input:
        st.session_state.api_key = api_key_input

    st.session_state.model = st.selectbox(
        "Model",
        ["gpt-4o-mini", "gpt-4o"],
        index=0,
        help="gpt-4o-mini is faster and cheaper; gpt-4o is more thorough.",
    )

    st.markdown('<div class="section-header">Options</div>', unsafe_allow_html=True)
    st.session_state.include_bias = st.toggle(
        "Include Bias Audit", value=st.session_state.include_bias
    )
    st.session_state.show_parsed = st.toggle(
        "Show Parsed Resume", value=st.session_state.show_parsed
    )

    st.markdown("---")
    if st.button("🗑️ Clear Results"):
        st.session_state.result = None
        st.session_state.batch_results = None
        st.rerun()

    st.markdown(
        '<div style="position:absolute;bottom:20px;left:0;right:0;text-align:center;'
        'color:#8b8fa8;font-size:0.72rem;">'
        '<a href="https://github.com" style="color:#6c63ff;text-decoration:none;">GitHub</a>'
        ' · Built with FastAPI + Streamlit</div>',
        unsafe_allow_html=True,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _score_color(score: int) -> str:
    """Return hex color code based on score tier."""
    if score >= 80:
        return "#00d4aa"
    elif score >= 60:
        return "#6c63ff"
    elif score >= 40:
        return "#ffa726"
    return "#ef5350"


def _rec_badge(rec: str) -> str:
    """Return HTML badge markup for a recommendation string."""
    cls_map = {
        "Strong Yes": "badge-strong-yes",
        "Yes": "badge-yes",
        "Maybe": "badge-maybe",
        "No": "badge-no",
    }
    cls = cls_map.get(rec, "badge-maybe")
    return f'<span class="badge {cls}">{rec}</span>'


def _call_api(resume_text: str, job_description: str) -> dict:
    """POST to /screen endpoint and return response dict."""
    payload = {
        "resume_text": resume_text,
        "job_description": job_description,
        "include_bias_audit": st.session_state.include_bias,
        "model": st.session_state.model,
        "openai_api_key": st.session_state.api_key or None,
    }
    resp = requests.post(f"{API_BASE}/screen", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


def _call_upload_api(pdf_bytes: bytes, job_description: str) -> dict:
    """POST to /screen/upload endpoint with PDF bytes and return response dict."""
    files = {"file": ("resume.pdf", pdf_bytes, "application/pdf")}
    data = {
        "job_description": job_description,
        "include_bias_audit": str(st.session_state.include_bias).lower(),
        "model": st.session_state.model,
        "openai_api_key": st.session_state.api_key or "",
    }
    resp = requests.post(f"{API_BASE}/screen/upload", files=files, data=data, timeout=120)
    resp.raise_for_status()
    return resp.json()


def _call_batch_api(resumes: list[dict], job_description: str) -> dict:
    """POST to /batch endpoint and return response dict."""
    payload = {
        "resumes": resumes,
        "job_description": job_description,
        "include_bias_audit": st.session_state.include_bias,
        "model": st.session_state.model,
        "openai_api_key": st.session_state.api_key or None,
    }
    resp = requests.post(f"{API_BASE}/batch", json=payload, timeout=300)
    resp.raise_for_status()
    return resp.json()


# ── Result renderer ───────────────────────────────────────────────────────────

def render_screening_result(data: dict):
    """Render the full screening result UI from an API response dict."""
    sr = data["screening_result"]
    score = data["fit_score"]
    sim = data["similarity_score"]
    rec = sr.get("recommendation", "Maybe")
    proc_ms = data["processing_time_ms"]
    color = _score_color(score)

    # ── Top metric row ──
    st.markdown('<div class="section-header">Screening Results</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        ring_bg = color + "22"
        st.markdown(
            f'<div class="card-sm">'
            f'<div class="metric-label">Fit Score</div>'
            f'<div class="score-ring-wrap">'
            f'<div class="score-ring" style="background:{ring_bg};color:{color};border:3px solid {color};">'
            f'{score}</div></div>'
            f'<div class="progress-wrap"><div class="progress-bar" style="width:{score}%;background:{color};"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="card-sm">'
            f'<div class="metric-label">Semantic Similarity</div>'
            f'<div class="metric-value" style="color:#6c63ff;">{sim:.1f}</div>'
            f'<div class="metric-sublabel">Vector match %</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="card-sm">'
            f'<div class="metric-label">Recommendation</div>'
            f'<div style="margin:14px 0;">{_rec_badge(rec)}</div>'
            f'<div class="metric-sublabel">AI decision</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="card-sm">'
            f'<div class="metric-label">Processing Time</div>'
            f'<div class="metric-value" style="color:#8b8fa8;">{proc_ms:,}</div>'
            f'<div class="metric-sublabel">milliseconds</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Summary ──
    summary = sr.get("summary", "")
    if summary:
        st.markdown(
            f'<div class="card" style="border-left:3px solid {color};">'
            f'<div class="metric-label">Summary</div>'
            f'<p style="margin:8px 0 0;line-height:1.6;color:#c8cad8;">{summary}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Strengths & Gaps ──
    col_l, col_r = st.columns(2)
    with col_l:
        strengths_html = "".join(
            f'<div class="strength-item">✓ {s}</div>'
            for s in sr.get("strengths", [])
        )
        st.markdown(
            f'<div class="card">'
            f'<div class="metric-label">Strengths</div>'
            f'<div style="margin-top:10px;">{strengths_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_r:
        gaps_html = "".join(
            f'<div class="gap-item">✗ {g}</div>'
            for g in sr.get("gaps", [])
        )
        st.markdown(
            f'<div class="card">'
            f'<div class="metric-label">Gaps</div>'
            f'<div style="margin-top:10px;">{gaps_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Skills ──
    col_m, col_x = st.columns(2)
    with col_m:
        chips = "".join(
            f'<span class="chip chip-match">{s}</span>'
            for s in sr.get("matched_skills", [])
        )
        st.markdown(
            f'<div class="card">'
            f'<div class="metric-label">✅ Matched Skills</div>'
            f'<div class="chips-wrap" style="margin-top:10px;">{chips or "<em style=\'color:#8b8fa8;\'>None identified</em>"}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_x:
        chips = "".join(
            f'<span class="chip chip-missing">{s}</span>'
            for s in sr.get("missing_skills", [])
        )
        st.markdown(
            f'<div class="card">'
            f'<div class="metric-label">❌ Missing Skills</div>'
            f'<div class="chips-wrap" style="margin-top:10px;">{chips or "<em style=\'color:#8b8fa8;\'>None identified</em>"}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Bias Audit ──
    bias = data.get("bias_audit")
    if bias:
        with st.expander("🔍 Bias Audit Report", expanded=False):
            if bias.get("clean"):
                st.markdown(
                    '<div class="card" style="border-color:#00d4aa;">'
                    '<span class="status-clean">✅ No bias flags detected</span>'
                    '<p style="color:#8b8fa8;font-size:0.85rem;margin-top:6px;">'
                    'The screening result appears free of identifiable bias across all 5 dimensions.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                flags = bias.get("flags", [])
                st.markdown(
                    f'<div class="card" style="border-color:#ffa726;">'
                    f'<span class="status-flagged">⚠️ {len(flags)} bias flag(s) detected — review recommended</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                for flag in flags:
                    sev = flag.get("severity", "low")
                    css_cls = f"bias-flag-{sev}"
                    dim_label = flag.get("dimension", "").replace("_", " ").title()
                    sev_label = sev.upper()
                    st.markdown(
                        f'<div class="{css_cls}">'
                        f'<strong style="font-size:0.85rem;">{dim_label}</strong> '
                        f'<span style="font-size:0.75rem;opacity:0.7;">[{sev_label}]</span>'
                        f'<p style="margin:4px 0 0;font-size:0.83rem;color:#c8cad8;">{flag.get("detail","")}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # ── Parsed Resume ──
    if st.session_state.show_parsed:
        parsed = data.get("parsed_resume", {})
        with st.expander("📄 Parsed Resume Fields", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Name:** {parsed.get('name') or '—'}")
                st.markdown(f"**Email:** {parsed.get('email') or '—'}")
                st.markdown(f"**Phone:** {parsed.get('phone') or '—'}")
                st.markdown(f"**Location:** {parsed.get('location') or '—'}")
                st.markdown(f"**Current Role:** {parsed.get('current_role') or '—'}")
                st.markdown(f"**Years Experience:** {parsed.get('total_years_experience') or '—'}")
            with col2:
                edu_list = parsed.get("education", [])
                if edu_list:
                    for e in edu_list:
                        st.markdown(f"**Education:** {e.get('degree','')} @ {e.get('institution','')} ({e.get('year','')})")
                certs = parsed.get("certifications", [])
                if certs:
                    st.markdown(f"**Certs:** {', '.join(certs)}")
                langs = parsed.get("languages", [])
                if langs:
                    st.markdown(f"**Languages:** {', '.join(langs)}")

            skills = parsed.get("skills", [])
            if skills:
                chips = "".join(f'<span class="chip chip-neutral">{s}</span>' for s in skills)
                st.markdown(
                    f'<div class="metric-label" style="margin-top:12px;">All Skills</div>'
                    f'<div class="chips-wrap">{chips}</div>',
                    unsafe_allow_html=True,
                )

            exp = parsed.get("work_experience", [])
            if exp:
                st.markdown("**Work Experience:**")
                for job in exp:
                    st.markdown(
                        f"- **{job.get('role','')}** at {job.get('company','')} "
                        f"({job.get('duration','')}): {job.get('description','')}"
                    )

            summary_text = parsed.get("summary")
            if summary_text:
                st.markdown(f"**Summary:** {summary_text}")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Single Screening", "📊 Batch Screening", "ℹ️ About"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SINGLE SCREENING
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Candidate Screening</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown(
            '<div style="font-weight:600;margin-bottom:8px;">📄 Resume</div>',
            unsafe_allow_html=True,
        )
        input_mode = st.radio(
            "Input type",
            ["Upload PDF", "Paste Text"],
            horizontal=True,
            label_visibility="collapsed",
        )

        pdf_file = None
        resume_text_input = ""

        if input_mode == "Upload PDF":
            pdf_file = st.file_uploader(
                "Drop PDF here",
                type=["pdf"],
                label_visibility="collapsed",
            )
            if pdf_file:
                st.markdown(
                    f'<div style="color:#00d4aa;font-size:0.85rem;margin-top:4px;">'
                    f'✓ {pdf_file.name} ({pdf_file.size / 1024:.1f} KB)</div>',
                    unsafe_allow_html=True,
                )
        else:
            resume_text_input = st.text_area(
                "Paste resume text",
                height=320,
                placeholder="Paste the candidate's full resume here...",
                label_visibility="collapsed",
            )

    with col_right:
        st.markdown(
            '<div style="font-weight:600;margin-bottom:8px;">💼 Job Description</div>',
            unsafe_allow_html=True,
        )
        jd_input = st.text_area(
            "Job description",
            height=320,
            placeholder="Paste the full job description here, including required skills, responsibilities, and qualifications...",
            label_visibility="collapsed",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    screen_btn = st.button("🚀 Screen Candidate", use_container_width=True)

    if screen_btn:
        # Validation
        has_resume = pdf_file is not None or len(resume_text_input.strip()) > 50
        has_jd = len(jd_input.strip()) > 20

        if not has_resume:
            st.error("Please provide a resume (PDF upload or pasted text).")
        elif not has_jd:
            st.error("Please provide a job description.")
        elif not st.session_state.api_key and not os.getenv("OPENAI_API_KEY"):
            st.error("Please enter your OpenAI API key in the sidebar.")
        else:
            status_messages = [
                "🔍 Parsing resume...",
                "🧮 Computing semantic similarity...",
                "🤖 Generating AI assessment...",
                "🛡️ Running bias audit..." if st.session_state.include_bias else "✅ Finalising...",
            ]
            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                for i, msg in enumerate(status_messages[:3]):
                    status_text.markdown(f'<span style="color:#6c63ff;">{msg}</span>', unsafe_allow_html=True)
                    progress_bar.progress((i + 1) * 22)
                    time.sleep(0.3)

                if pdf_file:
                    result = _call_upload_api(pdf_file.read(), jd_input)
                else:
                    result = _call_api(resume_text_input, jd_input)

                progress_bar.progress(100)
                status_text.markdown('<span style="color:#00d4aa;">✅ Complete!</span>', unsafe_allow_html=True)
                time.sleep(0.5)
                progress_bar.empty()
                status_text.empty()

                st.session_state.result = result

            except requests.exceptions.ConnectionError:
                progress_bar.empty()
                status_text.empty()
                st.error(f"Cannot connect to API at {API_BASE}. Is the backend running?")
            except requests.exceptions.HTTPError as e:
                progress_bar.empty()
                status_text.empty()
                try:
                    detail = e.response.json().get("detail", str(e))
                except Exception:
                    detail = str(e)
                st.error(f"API error: {detail}")
            except Exception as e:
                progress_bar.empty()
                status_text.empty()
                st.error(f"Unexpected error: {e}")

    if st.session_state.result:
        st.markdown("---")
        render_screening_result(st.session_state.result)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BATCH SCREENING
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Batch Resume Screening</div>', unsafe_allow_html=True)

    col_bl, col_br = st.columns([1, 1], gap="large")
    with col_bl:
        st.markdown('<div style="font-weight:600;margin-bottom:8px;">📁 Resume Files (up to 10 PDFs)</div>', unsafe_allow_html=True)
        batch_files = st.file_uploader(
            "Upload multiple PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if batch_files:
            st.markdown(
                f'<div style="color:#00d4aa;font-size:0.85rem;margin-top:4px;">'
                f'✓ {len(batch_files)} file(s) selected</div>',
                unsafe_allow_html=True,
            )
    with col_br:
        st.markdown('<div style="font-weight:600;margin-bottom:8px;">💼 Job Description</div>', unsafe_allow_html=True)
        batch_jd = st.text_area(
            "Batch JD",
            height=200,
            placeholder="Paste the job description to screen all candidates against...",
            label_visibility="collapsed",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    batch_btn = st.button("🚀 Screen All Candidates", use_container_width=True)

    if batch_btn:
        if not batch_files:
            st.error("Please upload at least one PDF.")
        elif len(batch_files) > 10:
            st.error("Maximum 10 files per batch.")
        elif len(batch_jd.strip()) < 20:
            st.error("Please provide a job description.")
        elif not st.session_state.api_key and not os.getenv("OPENAI_API_KEY"):
            st.error("Please enter your OpenAI API key in the sidebar.")
        else:
            with st.spinner(f"Screening {len(batch_files)} candidate(s)... this may take a minute..."):
                try:
                    # Read all PDF bytes and send as text (via quick extraction)
                    # For batch, we send raw bytes for each file to the backend
                    resumes_payload = []
                    for f in batch_files[:10]:
                        # We read bytes here; backend will parse the PDF
                        # Since /batch takes text, we do a quick pre-extract using the upload endpoint
                        # Actually we send to /screen/upload per file then aggregate client-side
                        pass

                    # Better: upload each file individually and aggregate
                    results_list = []
                    prog = st.progress(0)
                    for idx, f in enumerate(batch_files[:10]):
                        r = _call_upload_api(f.read(), batch_jd)
                        r["_filename"] = f.name
                        results_list.append(r)
                        prog.progress(int((idx + 1) / len(batch_files) * 100))

                    prog.empty()
                    st.session_state.batch_results = results_list
                    st.success(f"✅ Screened {len(results_list)} candidates successfully!")

                except requests.exceptions.ConnectionError:
                    st.error(f"Cannot connect to API at {API_BASE}.")
                except requests.exceptions.HTTPError as e:
                    try:
                        detail = e.response.json().get("detail", str(e))
                    except Exception:
                        detail = str(e)
                    st.error(f"API error: {detail}")
                except Exception as e:
                    st.error(f"Batch processing error: {e}")

    if st.session_state.batch_results:
        st.markdown('<div class="section-header">Batch Results</div>', unsafe_allow_html=True)

        rows = []
        for r in st.session_state.batch_results:
            parsed = r.get("parsed_resume", {})
            sr = r.get("screening_result", {})
            bias = r.get("bias_audit", {})
            rows.append({
                "Candidate Name": parsed.get("name") or r.get("_filename", "Unknown"),
                "Fit Score": r.get("fit_score", 0),
                "Similarity %": round(r.get("similarity_score", 0), 1),
                "Recommendation": sr.get("recommendation", "—"),
                "Bias Clean": "✅ Clean" if (bias or {}).get("clean", True) else "⚠️ Flagged",
                "File": r.get("_filename", ""),
            })

        df = pd.DataFrame(rows)

        def _color_rec(val):
            colors = {
                "Strong Yes": "background-color:#00d4aa22;color:#00d4aa",
                "Yes": "background-color:#6c63ff22;color:#6c63ff",
                "Maybe": "background-color:#ffa72622;color:#ffa726",
                "No": "background-color:#ef535022;color:#ef5350",
            }
            return colors.get(val, "")

        styled = df.style.applymap(_color_rec, subset=["Recommendation"])
        st.dataframe(styled, use_container_width=True, height=300)

        # CSV download
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            "⬇️ Download Results as CSV",
            data=csv_buffer.getvalue(),
            file_name="screening_results.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">How It Works</div>', unsafe_allow_html=True)

    a1, a2, a3, a4, a5 = st.columns(5)
    steps = [
        ("📄", "Resume Ingestion", "PDF → PyMuPDF text extraction or raw text input"),
        ("🔬", "Structured Parsing", "GPT-4o-mini extracts 13 structured fields from freeform text"),
        ("🧮", "Semantic Similarity", "all-MiniLM-L6-v2 + FAISS cosine similarity vs JD"),
        ("🤖", "AI Screening", "Few-shot GPT-4o-mini generates fit score, strengths, gaps"),
        ("🛡️", "Bias Audit", "Separate LLM pass checks 5 bias dimensions"),
    ]
    for col, (icon, title, desc) in zip([a1, a2, a3, a4, a5], steps):
        with col:
            st.markdown(
                f'<div class="arch-box">'
                f'<div class="arch-icon">{icon}</div>'
                f'<div class="arch-title">{title}</div>'
                f'<div class="arch-desc">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Tech Stack</div>', unsafe_allow_html=True)

    stack = [
        ("Backend", ["FastAPI", "Uvicorn", "Python 3.11", "Pydantic v2"]),
        ("AI / ML", ["OpenAI GPT-4o-mini", "sentence-transformers", "FAISS", "LangChain"]),
        ("Document", ["PyMuPDF", "python-multipart"]),
        ("Frontend", ["Streamlit 1.35", "Pandas", "Custom CSS"]),
        ("DevOps", ["Docker", "docker-compose", "Render"]),
    ]
    for category, techs in stack:
        chips = " ".join(f'<span class="tech-badge">{t}</span>' for t in techs)
        st.markdown(
            f'<div class="card" style="padding:14px 20px;margin-bottom:10px;">'
            f'<span style="color:#8b8fa8;font-size:0.75rem;text-transform:uppercase;'
            f'letter-spacing:0.08em;font-weight:600;">{category}</span> &nbsp; {chips}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Scoring Guide</div>', unsafe_allow_html=True)
    score_rows = [
        ("#00d4aa", "80 – 100", "Strong Match", "Candidate exceeds most requirements → Strong Yes"),
        ("#6c63ff", "60 – 79",  "Good Match",   "Meets core requirements with minor gaps → Yes"),
        ("#ffa726", "40 – 59",  "Partial Match","Meets some requirements, notable gaps → Maybe"),
        ("#ef5350", "0 – 39",   "Weak Match",   "Lacks key requirements → No"),
    ]
    for color, rng, label, desc in score_rows:
        st.markdown(
            f'<div class="card" style="padding:12px 20px;border-left:4px solid {color};margin-bottom:8px;">'
            f'<span style="color:{color};font-weight:700;font-size:1rem;">{rng}</span> &nbsp;'
            f'<span style="color:#e8eaf0;font-weight:600;">{label}</span> &nbsp;'
            f'<span style="color:#8b8fa8;font-size:0.85rem;">— {desc}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
