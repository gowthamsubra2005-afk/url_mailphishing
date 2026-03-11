"""
app.py
======
Intelligent Phishing Detection and Alert System
-----------------------------------------------
Main Streamlit application — wires together:
  • ML model predictions (TF-IDF + Random Forest / GBM)
  • SQLite scan history database
  • Interactive Streamlit UI with real-time visual feedback
  • CSV export of scan history
  • Automated Email Inbox Monitor (IMAP + SMTP alerts)
  • Manual email phishing scanner

Run: streamlit run app.py
"""

import os
import io
import sqlite3
import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# Feature-engineering module (our own)
from url_features import extract_features, is_url

# URLFeatureExtractor must be importable so joblib can unpickle the trained model
# (the sklearn pipeline was saved with this class embedded in it)
from dataset_creator import URLFeatureExtractor  # noqa: F401

# Email monitor module
from email_monitor import (
    EmailMonitorConfig,
    start_monitor,
    stop_monitor,
    get_monitor,
    fetch_email_scans,
    init_email_scan_table,
    send_alert_email,
)

# SHAP for explainability (graceful fallback if not installed)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_PATH = "phishing_model.joblib"
DB_PATH    = "scan_history.db"

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PhishGuard AI — Intelligent Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS  — cybersecurity dark-mode premium aesthetic
# =============================================================================
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global resets ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.main { background: #090e1a; }
.stApp { background: linear-gradient(135deg, #090e1a 0%, #0d1527 50%, #0a1020 100%); }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1527 0%, #0a1020 100%);
    border-right: 1px solid rgba(0,212,255,0.15);
}
[data-testid="stSidebar"] * { color: #c8d6e5 !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: rgba(0,212,255,0.05);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 12px;
    padding: 16px;
}

/* ── Text area ── */
.stTextArea textarea {
    background: #0d1527 !important;
    color: #00d4ff !important;
    border: 1px solid rgba(0,212,255,0.3) !important;
    border-radius: 10px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
}
.stTextArea textarea:focus {
    border-color: #00d4ff !important;
    box-shadow: 0 0 0 2px rgba(0,212,255,0.15) !important;
}

/* ── Primary button ── */
.stButton > button {
    background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 16px !important;
    padding: 14px 36px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 24px rgba(0,212,255,0.3) !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(0,212,255,0.45) !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #1a2a4a 0%, #1e3a5f 100%) !important;
    color: #00d4ff !important;
    border: 1px solid rgba(0,212,255,0.4) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}

/* ── Alert boxes ── */
.alert-safe {
    background: linear-gradient(135deg, rgba(0,200,83,0.12) 0%, rgba(0,200,83,0.05) 100%);
    border: 1px solid rgba(0,200,83,0.5);
    border-left: 4px solid #00c853;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 16px 0;
    color: #b9f6ca;
}
.alert-phishing {
    background: linear-gradient(135deg, rgba(255,23,68,0.12) 0%, rgba(255,23,68,0.05) 100%);
    border: 1px solid rgba(255,23,68,0.5);
    border-left: 4px solid #ff1744;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 16px 0;
    color: #ff8a80;
}
.alert-title {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 6px;
    letter-spacing: 0.5px;
}
.alert-sub {
    font-size: 14px;
    opacity: 0.85;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Section headers ── */
.section-header {
    color: #00d4ff;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(0,212,255,0.2);
    margin-bottom: 16px;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    background: rgba(13,21,39,0.8) !important;
    border: 1px solid rgba(0,212,255,0.15) !important;
    border-radius: 10px !important;
}

/* ── Divider ── */
hr { border-color: rgba(0,212,255,0.12) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #090e1a; }
::-webkit-scrollbar-thumb { background: rgba(0,212,255,0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATABASE MODULE
# =============================================================================

def get_db_connection() -> sqlite3.Connection:
    """Return a SQLite connection with row_factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the scan_history table if it doesn't exist."""
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            content     TEXT    NOT NULL,
            result      TEXT    NOT NULL,
            risk_score  REAL    NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_scan(content: str, result: str, risk_score: float) -> None:
    """
    Insert a new scan record into the database.

    Parameters
    ----------
    content    : The raw URL or message submitted by the user.
    result     : 'Safe' or 'Phishing'
    risk_score : Float [0.0, 1.0] — probability of phishing.
    """
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO scan_history (timestamp, content, result, risk_score) VALUES (?, ?, ?, ?)",
        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), content, result, round(risk_score, 4))
    )
    conn.commit()
    conn.close()


def fetch_history() -> pd.DataFrame:
    """Retrieve all scan records ordered by most recent first."""
    conn = get_db_connection()
    df = pd.read_sql_query(
        "SELECT id, timestamp, content, result, risk_score FROM scan_history ORDER BY id DESC",
        conn
    )
    conn.close()
    return df


def get_stats() -> dict:
    """Return aggregate statistics for the dashboard metrics."""
    conn = get_db_connection()
    cursor = conn.cursor()
    total    = cursor.execute("SELECT COUNT(*) FROM scan_history").fetchone()[0]
    phishing = cursor.execute("SELECT COUNT(*) FROM scan_history WHERE result='Phishing'").fetchone()[0]
    safe     = cursor.execute("SELECT COUNT(*) FROM scan_history WHERE result='Safe'").fetchone()[0]
    avg_risk = cursor.execute("SELECT AVG(risk_score) FROM scan_history").fetchone()[0] or 0.0
    conn.close()
    return {"total": total, "phishing": phishing, "safe": safe, "avg_risk": avg_risk}


# =============================================================================
# ML MODULE
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_model() -> object:
    """
    Load the trained scikit-learn pipeline from disk.
    Returns None if the model file is missing (prompts user to train first).
    """
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def predict(model, text: str) -> tuple[str, float]:
    """
    Run inference on a single text input.

    Returns
    -------
    result     : 'Safe' or 'Phishing'
    risk_score : Probability of phishing [0.0, 1.0]
    """
    from url_features import extract_features   # local import to avoid circular issues

    # ── ML model probability ──────────────────────────────────────────────────
    proba    = model.predict_proba([text])[0]
    ml_score = float(proba[1])       # P(phishing)

    # ── Rule-based score from URL feature engineering ─────────────────────────
    feats      = extract_features(text)
    rule_score = feats["risk_score_manual"] / 100.0   # normalised 0–1

    # ── Hybrid score: 60% ML + 40% rules ─────────────────────────────────────
    hybrid = 0.60 * ml_score + 0.40 * rule_score

    # ── Hard overrides for critical unambiguous indicators ────────────────────
    # If any single definitive red-flag is present, score is floored at 0.65
    CRITICAL_FLAGS = (
        feats.get("has_ip_address"),       # raw IP in URL
        feats.get("suspicious_tld"),       # .tk / .ml / .xyz etc.
        feats.get("brand_impersonation"),  # brand name in wrong domain
        feats.get("at_symbol"),            # @ in URL
        feats.get("hex_encoded") and feats.get("keyword_count", 0) >= 1,
        feats.get("double_slash_trick"),
    )
    if any(CRITICAL_FLAGS):
        hybrid = max(hybrid, 0.65)

    # If multiple critical indicators stacked, push higher
    n_critical = sum(bool(f) for f in CRITICAL_FLAGS)
    if n_critical >= 2:
        hybrid = max(hybrid, 0.80)

    # ── Legitimate site guard: known good domains scored very low ─────────────
    from url_features import LEGITIMATE_DOMAINS
    text_l = text.lower()
    is_clean_legit = any(
        text_l.startswith(f"https://{d}") or text_l.startswith(f"https://www.{d}")
        for d in LEGITIMATE_DOMAINS
    )
    if is_clean_legit and hybrid > 0.4:
        hybrid = min(hybrid, 0.15)   # cap at 15% for known-clean HTTPS domains

    risk_score = round(min(max(hybrid, 0.0), 1.0), 4)
    result     = "Phishing" if risk_score >= 0.5 else "Safe"
    return result, risk_score



# =============================================================================
# UI COMPONENTS
# =============================================================================

def render_gauge(risk_score: float) -> go.Figure:
    """Render a Plotly gauge chart for the risk score percentage."""
    pct   = round(risk_score * 100, 1)
    color = "#ff1744" if risk_score >= 0.5 else ("#ffab00" if risk_score >= 0.25 else "#00c853")

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = pct,
        number= {"suffix": "%", "font": {"size": 42, "color": color, "family": "Inter"}},
        title = {"text": "Phishing Risk Score", "font": {"size": 16, "color": "#8899aa", "family": "Inter"}},
        delta = {"reference": 50, "increasing": {"color": "#ff1744"}, "decreasing": {"color": "#00c853"}},
        gauge = {
            "axis"     : {"range": [0, 100], "tickwidth": 1, "tickcolor": "#8899aa",
                          "tickfont": {"color": "#8899aa"}},
            "bar"      : {"color": color, "thickness": 0.25},
            "bgcolor"  : "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps"    : [
                {"range": [0, 25],  "color": "rgba(0,200,83,0.08)"},
                {"range": [25, 50], "color": "rgba(255,171,0,0.08)"},
                {"range": [50, 100],"color": "rgba(255,23,68,0.08)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.8, "value": pct},
        },
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        margin       = dict(l=20, r=20, t=40, b=10),
        height       = 260,
        font_color   = "#8899aa",
    )
    return fig


def render_result_alert(result: str, risk_score: float, content: str) -> None:
    """Display the colour-coded verdict alert card."""
    pct = round(risk_score * 100, 1)

    if result == "Safe":
        icon  = "✅"
        cls   = "alert-safe"
        label = "SAFE — No Phishing Detected"
        tip   = f"Risk score: {pct}% — Confidence: {round((1-risk_score)*100, 1)}% safe."
    else:
        icon  = "🚨"
        cls   = "alert-phishing"
        label = "THREAT DETECTED — Phishing Content"
        tip   = f"Risk score: {pct}% — This content exhibits strong phishing indicators."

    preview = content[:120] + "..." if len(content) > 120 else content
    st.markdown(f"""
    <div class="{cls}">
        <div class="alert-title">{icon} &nbsp; {label}</div>
        <div class="alert-sub">Input: {preview}</div>
        <div class="alert-sub" style="margin-top:6px">{tip}</div>
    </div>
    """, unsafe_allow_html=True)


def style_result_row(val):
    """Colour-code the Result column in the history dataframe."""
    if val == "Phishing":
        return "color: #ff5252; font-weight: 600;"
    return "color: #69f0ae; font-weight: 600;"


def style_risk_row(val):
    """Colour-code the Risk Score column."""
    if val >= 0.75:
        return "color: #ff5252;"
    if val >= 0.5:
        return "color: #ff6d00;"
    if val >= 0.25:
        return "color: #ffab00;"
    return "color: #69f0ae;"


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar(stats: dict) -> None:
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 20px 0 10px'>
            <div style='font-size:48px'>🛡️</div>
            <div style='font-size:22px; font-weight:700; color:#00d4ff; letter-spacing:1px'>
                PhishGuard AI
            </div>
            <div style='font-size:12px; color:#8899aa; margin-top:4px'>
                Intelligent Threat Detection Engine
            </div>
        </div>
        <hr/>
        """, unsafe_allow_html=True)

        st.markdown("#### 📊 Session Statistics")
        col1, col2 = st.columns(2)
        col1.metric("Total Scans",   stats["total"])
        col2.metric("Threats Found", stats["phishing"])
        col1.metric("Safe",          stats["safe"])
        col2.metric("Avg Risk",      f"{round(stats['avg_risk']*100,1)}%")

        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown("""
        <div style='font-size:12px; color:#8899aa; line-height:1.7'>
            <b style='color:#00d4ff'>How it works:</b><br>
            ① Paste a URL or email message<br>
            ② Click <b>Check for Threats</b><br>
            ③ View instant ML analysis<br>
            ④ Results logged to SQLite DB
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown("""
        <div style='font-size:11px; color:#556677; text-align:center'>
            Model: TF-IDF + Random Forest<br>
            Trained on 6 000 synthetic samples<br>
            <span style='color:#00d4ff'>v1.0.0</span>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    # Initialise database
    init_db()

    # Load ML model
    model = load_model()

    # Fetch current stats for sidebar
    stats = get_stats()
    render_sidebar(stats)

    # ── Hero header ──────────────────────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding: 30px 0 10px'>
        <h1 style='font-size:42px; font-weight:800;
                   background: linear-gradient(135deg, #00d4ff, #7b2ff7);
                   -webkit-background-clip: text;
                   -webkit-text-fill-color: transparent;
                   letter-spacing: -1px; margin-bottom:6px'>
            🛡️ Intelligent Phishing Detection System
        </h1>
        <p style='color:#8899aa; font-size:16px; margin:0'>
            Powered by Machine Learning · Real-time threat analysis · SQLite audit logging
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # ── Guard: model not found ────────────────────────────────────────────────
    if model is None:
        st.error("""
        **⚠️ Model Not Found** — `phishing_model.joblib` is missing.

        Please run the training script first:
        ```bash
        python dataset_creator.py
        ```
        Then refresh this page.
        """)
        st.stop()

    # ── Two-column layout ─────────────────────────────────────────────────────
    left_col, right_col = st.columns([1.2, 1], gap="large")

    # ============================================================
    # LEFT: Input + Analysis
    # ============================================================
    with left_col:
        st.markdown('<div class="section-header">🔍 Threat Analysis</div>', unsafe_allow_html=True)

        # ── Helper: run analysis and store results in session_state ───────
        def run_analysis(text: str):
            """Predict and persist results. Called by button AND quick-examples."""
            text = text.strip()
            if not text:
                return False
            result, risk_score = predict(model, text)
            log_scan(text, result, risk_score)

            # Feature 1: URL Feature Engineering
            feats = extract_features(text)
            st.session_state["last_features"] = feats

            # Feature 2: SHAP Explainability
            if SHAP_AVAILABLE:
                try:
                    clf        = model.named_steps["clf"]
                    vectorizer = model.named_steps["tfidf"]
                    X_vec      = vectorizer.transform([text])
                    explainer  = shap.TreeExplainer(clf)
                    shap_vals  = explainer.shap_values(X_vec)
                    # shap_vals[1] = phishing class contributions
                    feature_names = vectorizer.get_feature_names_out()
                    contributions = shap_vals[1][0]          # shape (n_features,)
                    # Top 10 most influential features
                    top_idx   = np.argsort(np.abs(contributions))[::-1][:10]
                    top_feats = [(feature_names[i], float(contributions[i]))
                                 for i in top_idx]
                    st.session_state["last_shap"] = top_feats
                except Exception:
                    st.session_state["last_shap"] = []
            st.session_state["last_result"]     = result
            st.session_state["last_risk_score"]  = risk_score
            st.session_state["last_content"]     = text
            return True

        # ── Quick-example buttons: one click fills + analyses immediately ─
        with st.expander("💡 Load a quick example"):
            ex_col1, ex_col2 = st.columns(2)

            if ex_col1.button("⚠️ Phishing URL", key="ex_phish_url"):
                example = "http://paypal-secure-verify.tk/account/confirm?user=abc&token=xyz123"
                run_analysis(example)
                st.session_state["_prefill"] = example
                st.rerun()

            if ex_col2.button("✅ Safe URL", key="ex_safe_url"):
                example = "https://www.amazon.com/login"
                run_analysis(example)
                st.session_state["_prefill"] = example
                st.rerun()

            if ex_col1.button("⚠️ Phishing Email", key="ex_phish_email"):
                example = (
                    "URGENT: Your PayPal account has been suspended! "
                    "Verify immediately at http://paypal-login.ml/verify?session=abc"
                )
                run_analysis(example)
                st.session_state["_prefill"] = example
                st.rerun()

            if ex_col2.button("✅ Safe Email", key="ex_safe_email"):
                example = "Hi John, your order #82943 has been shipped and will arrive by March 5."
                run_analysis(example)
                st.session_state["_prefill"] = example
                st.rerun()

        # ── Text area ─────────────────────────────────────────────────────
        # When _prefill is set, we must wipe the widget's own session key
        # first — otherwise Streamlit ignores value= and shows stale text.
        if "_prefill" in st.session_state:
            prefill_text = st.session_state.pop("_prefill")
            # Clear the widget's internal state so value= takes effect
            st.session_state.pop("user_input_area", None)
        else:
            prefill_text = ""

        user_input = st.text_area(
            label="Paste a URL or message below:",
            value=prefill_text,
            placeholder=(
                "Examples:\n"
                "  https://paypal-secure-login.tk/verify?id=abc123\n"
                "  Your account is suspended! Click here: http://bit.ly/xyz\n"
                "  https://www.google.com/\n"
            ),
            height=180,
            key="user_input_area",
        )

        # ── Manual Analyse button ─────────────────────────────────────────
        if st.button("🔎 Check for Threats", key="analyse_btn"):
            if not user_input.strip():
                st.warning("⚠️ Please enter a URL or message before analysing.")
            else:
                with st.spinner("🔄 Analysing for threats ..."):
                    run_analysis(user_input)
                st.rerun()

        # ── Show result alert (persists across reruns) ────────────────────
        if "last_result" in st.session_state:
            st.markdown("<hr/>", unsafe_allow_html=True)
            render_result_alert(
                st.session_state["last_result"],
                st.session_state["last_risk_score"],
                st.session_state["last_content"],
            )

    # ============================================================
    # RIGHT: Gauge + Feature Engineering + SHAP
    # ============================================================
    with right_col:
        st.markdown('<div class="section-header">📈 Risk Intelligence</div>', unsafe_allow_html=True)

        if "last_result" in st.session_state:
            risk_score = st.session_state["last_risk_score"]
            result     = st.session_state["last_result"]

            # Gauge chart
            fig = render_gauge(risk_score)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            # Progress bar
            pct = round(risk_score * 100, 1)
            st.markdown(f"**Risk Level: {pct}%**")
            st.progress(risk_score)

            # Threat indicator pills
            st.markdown("<br>", unsafe_allow_html=True)
            low_c  = "#00c853" if risk_score < 0.25 else "#2a2a2a"
            med_c  = "#ffab00" if 0.25 <= risk_score < 0.5 else "#2a2a2a"
            high_c = "#ff1744" if risk_score >= 0.5 else "#2a2a2a"
            st.markdown(f"""
            <div style='display:flex; gap:10px; justify-content:center; margin-top:8px'>
                <span style='background:{low_c}22; border:1px solid {low_c}55;
                             color:{low_c}; border-radius:20px; padding:4px 16px;
                             font-size:13px; font-weight:600'>LOW</span>
                <span style='background:{med_c}22; border:1px solid {med_c}55;
                             color:{med_c}; border-radius:20px; padding:4px 16px;
                             font-size:13px; font-weight:600'>MEDIUM</span>
                <span style='background:{high_c}22; border:1px solid {high_c}55;
                             color:{high_c}; border-radius:20px; padding:4px 16px;
                             font-size:13px; font-weight:600'>HIGH</span>
            </div>
            """, unsafe_allow_html=True)

            # Confidence interpretation
            st.markdown("<br>", unsafe_allow_html=True)
            confidence = abs(risk_score - 0.5) * 2 * 100
            level = "Very High" if confidence > 80 else ("High" if confidence > 50 else "Moderate")
            st.info(f"**Model Confidence:** {round(confidence, 1)}% ({level})")

            # ── Feature 1: URL Feature Engineering breakdown ──────────────
            if "last_features" in st.session_state:
                feats = st.session_state["last_features"]
                with st.expander("🔬 URL Feature Engineering Breakdown", expanded=True):

                    # Risk flags (red warnings)
                    if feats.get("risk_flags"):
                        st.markdown("**🚩 Threat Indicators Detected:**")
                        for flag in feats["risk_flags"]:
                            st.markdown(
                                f"<div style='background:rgba(255,23,68,0.08); border-left:3px solid #ff1744;"
                                f"padding:6px 12px; border-radius:4px; margin:4px 0;"
                                f"color:#ff8a80; font-size:13px'>⚠️ {flag}</div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        st.markdown(
                            "<div style='background:rgba(0,200,83,0.08); border-left:3px solid #00c853;"
                            "padding:6px 12px; border-radius:4px; color:#b9f6ca; font-size:13px'>"
                            "✅ No rule-based threat indicators detected</div>",
                            unsafe_allow_html=True,
                        )

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("**📋 Extracted Feature Values:**")

                    def _bool_badge(val):
                        if val is True:
                            return "🔴 Yes"
                        if val is False:
                            return "🟢 No"
                        return str(val)

                    feature_rows = [
                        ("Input Type",          "URL" if feats.get("is_url") else "Message/Text"),
                        ("URL Length",          str(feats.get("url_length", 0))),
                        ("Has HTTPS",           _bool_badge(feats.get("has_https", False))),
                        ("HTTP Only (no TLS)",  _bool_badge(feats.get("has_http_only", False))),
                        ("IP in URL",           _bool_badge(feats.get("has_ip_address", False))),
                        ("Non-Standard Port",   _bool_badge(feats.get("has_port", False))),
                        ("@ Symbol",            _bool_badge(feats.get("at_symbol", False))),
                        ("Suspicious TLD",      feats.get("tld_found", "None") or "None"),
                        ("Brand Impersonation", feats.get("impersonated_brand", "") or "None"),
                        ("Hex Encoding",        _bool_badge(feats.get("hex_encoded", False))),
                        ("Subdomain Depth",     str(feats.get("subdomain_count", 0))),
                        ("Path Depth",          str(feats.get("path_depth", 0))),
                        ("Special Chars",       str(feats.get("special_chars", 0))),
                        ("Digit Ratio",         str(feats.get("digit_ratio", 0.0))),
                        ("Domain Entropy",      str(feats.get("entropy", 0.0))),
                        ("Phishing Keywords",   str(feats.get("keyword_count", 0))),
                        ("Rule-based Risk",     f"{feats.get('risk_score_manual', 0)}%"),
                    ]

                    feat_df = pd.DataFrame(feature_rows, columns=["Feature", "Value"])
                    st.dataframe(
                        feat_df,
                        use_container_width=True,
                        hide_index=True,
                        height=340,
                    )

                    # Keywords found
                    kws = feats.get("keywords_found", [])
                    if kws:
                        st.markdown(
                            f"**Keywords:** " +
                            " ".join(
                                f"<span style='background:#ff174422;border:1px solid #ff174455;"
                                f"color:#ff8a80;padding:2px 8px;border-radius:12px;"
                                f"font-size:12px;margin:2px'>{k}</span>"
                                for k in kws
                            ),
                            unsafe_allow_html=True,
                        )

            # ── Feature 2: SHAP Explainability ───────────────────────────
            shap_data = st.session_state.get("last_shap", None)
            if SHAP_AVAILABLE and shap_data is not None and len(shap_data) > 0:
                with st.expander("🧠 SHAP — Why did the model decide this?", expanded=False):
                    st.markdown(
                        "<span style='color:#8899aa;font-size:13px'>"
                        "Positive values (red) push toward <b>Phishing</b>. "
                        "Negative values (green) push toward <b>Safe</b>.</span>",
                        unsafe_allow_html=True,
                    )
                    names  = [f'"{n}"' for n, _ in shap_data]
                    values = [v for _, v in shap_data]
                    colors = ["#ff1744" if v > 0 else "#00c853" for v in values]

                    shap_fig = go.Figure(go.Bar(
                        x=values,
                        y=names,
                        orientation="h",
                        marker_color=colors,
                        marker_line=dict(width=0),
                        hovertemplate="Feature: %{y}<br>SHAP: %{x:.4f}<extra></extra>",
                    ))
                    shap_fig.update_layout(
                        title="Top 10 Most Influential n-gram Features",
                        height=340,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#8899aa", family="Inter", size=11),
                        margin=dict(l=10, r=20, t=40, b=10),
                        xaxis=dict(
                            title="SHAP Value",
                            gridcolor="rgba(0,212,255,0.06)",
                            zeroline=True,
                            zerolinecolor="rgba(0,212,255,0.3)",
                        ),
                        yaxis=dict(autorange="reversed"),
                    )
                    st.plotly_chart(shap_fig, use_container_width=True,
                                    config={"displayModeBar": False})

            elif not SHAP_AVAILABLE:
                st.caption("💡 Install `shap` to enable ML explainability: `pip install shap`")

        else:
            st.markdown("""
            <div style='background:rgba(0,212,255,0.04); border:1px dashed rgba(0,212,255,0.2);
                        border-radius:12px; padding:60px 20px; text-align:center; color:#556677'>
                <div style='font-size:48px; margin-bottom:12px'>🎯</div>
                <div style='font-size:15px'>Run an analysis to see<br>the risk gauge here</div>
            </div>
            """, unsafe_allow_html=True)



    # ============================================================
    # TABBED DASHBOARD
    # ============================================================
    st.markdown("<hr/>", unsafe_allow_html=True)
    tab_hist, tab_analytics, tab_import, tab_monitor, tab_inbox = st.tabs([
        "🗄️  Scan History",
        "📊  Analytics",
        "📂  Import & Analyze",
        "📧  Email Monitor",
        "📬  Inbox Scanner",
    ])

    history_df = fetch_history()

    # ================================================================
    # TAB 1 — SCAN HISTORY
    # ================================================================
    with tab_hist:
        if history_df.empty:
            st.info("No scans recorded yet. Run your first analysis above!")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("📋 Total Scans",       len(history_df))
            m2.metric("🚨 Phishing Detected",  len(history_df[history_df["result"] == "Phishing"]))
            m3.metric("✅ Safe",               len(history_df[history_df["result"] == "Safe"]))
            m4.metric("📊 Avg Risk Score",     f"{round(history_df['risk_score'].mean() * 100, 1)}%")

            st.markdown("<br>", unsafe_allow_html=True)

            display_df = history_df.copy()
            display_df["risk_score"] = display_df["risk_score"].apply(lambda x: round(x * 100, 2))
            display_df.rename(columns={
                "id": "ID", "timestamp": "Timestamp", "content": "Content",
                "result": "Result", "risk_score": "Risk Score (%)"
            }, inplace=True)

            styled = (
                display_df.style
                .applymap(style_result_row, subset=["Result"])
                .applymap(style_risk_row,   subset=["Risk Score (%)"])
                .set_properties(**{"background-color": "rgba(13,21,39,0.6)",
                                   "color": "#c8d6e5", "font-size": "13px"})
                .set_table_styles([{"selector": "thead th",
                                    "props": [("background-color", "#0d1527"),
                                              ("color", "#00d4ff"), ("font-weight", "600"),
                                              ("text-transform", "uppercase"),
                                              ("font-size", "12px")]}])
                .format({"Risk Score (%)": "{:.2f}"})
            )
            st.dataframe(styled, use_container_width=True, height=380)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Export scan log:**")
            exp1, exp2, exp3 = st.columns(3)

            # CSV export
            csv_buf = io.StringIO()
            history_df.to_csv(csv_buf, index=False)
            exp1.download_button(
                "📥 Download CSV", data=csv_buf.getvalue(),
                file_name=f"phishguard_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv", key="dl_csv",
            )

            # JSON export
            exp2.download_button(
                "📥 Download JSON",
                data=history_df.to_json(orient="records", indent=2),
                file_name=f"phishguard_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json", key="dl_json",
            )

            # TXT export
            lines = []
            for _, row in history_df.iterrows():
                lines.append(
                    f"[{row['timestamp']}] [{row['result'].upper()}] "
                    f"Risk={round(row['risk_score']*100,1)}% | {row['content']}"
                )
            exp3.download_button(
                "📥 Download TXT",
                data="\n".join(lines),
                file_name=f"phishguard_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain", key="dl_txt",
            )

    # ================================================================
    # TAB 2 — ANALYTICS
    # ================================================================
    with tab_analytics:
        if history_df.empty:
            st.info("Run at least a few scans to see analytics here.")
        else:
            df = history_df.copy()
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["date"]      = df["timestamp"].dt.date
            df["hour"]      = df["timestamp"].dt.hour
            df["risk_pct"]  = (df["risk_score"] * 100).round(1)

            PLOTLY_LAYOUT = dict(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#8899aa", family="Inter"),
                margin=dict(l=30, r=20, t=50, b=30),
            )

            # ── Row 1: Donut + Daily trend ────────────────────────────────
            c1, c2 = st.columns(2)

            # Donut — Safe vs Phishing
            with c1:
                counts   = df["result"].value_counts()
                safe_n   = counts.get("Safe", 0)
                phish_n  = counts.get("Phishing", 0)
                donut = go.Figure(go.Pie(
                    labels=["Safe", "Phishing"],
                    values=[safe_n, phish_n],
                    hole=0.62,
                    marker=dict(colors=["#00c853", "#ff1744"],
                                line=dict(color="#090e1a", width=3)),
                    textinfo="label+percent",
                    textfont=dict(color="#c8d6e5", size=13),
                ))
                donut.add_annotation(
                    text=f"<b>{len(df)}</b><br>Scans",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=18, color="#00d4ff"),
                )
                donut.update_layout(title="Safe vs Phishing Distribution",
                                     height=320, showlegend=True,
                                     legend=dict(orientation="h", y=-0.1),
                                     **PLOTLY_LAYOUT)
                st.plotly_chart(donut, use_container_width=True,
                                config={"displayModeBar": False})

            # Bar — Daily scan counts
            with c2:
                daily = df.groupby(["date", "result"]).size().reset_index(name="count")
                bar = go.Figure()
                for label, color in [("Safe", "#00c853"), ("Phishing", "#ff1744")]:
                    sub = daily[daily["result"] == label]
                    bar.add_trace(go.Bar(
                        x=sub["date"].astype(str), y=sub["count"],
                        name=label, marker_color=color, opacity=0.85,
                    ))
                bar.update_layout(title="Daily Scan Volume", barmode="stack",
                                  height=320, xaxis_title="Date",
                                  yaxis_title="Scans",
                                  legend=dict(orientation="h", y=1.12),
                                  **PLOTLY_LAYOUT)
                bar.update_xaxes(gridcolor="rgba(0,212,255,0.06)")
                bar.update_yaxes(gridcolor="rgba(0,212,255,0.06)")
                st.plotly_chart(bar, use_container_width=True,
                                config={"displayModeBar": False})

            # ── Row 2: Risk histogram + Trend line ───────────────────────
            c3, c4 = st.columns(2)

            # Histogram — Risk score distribution
            with c3:
                hist = go.Figure()
                hist.add_trace(go.Histogram(
                    x=df[df["result"] == "Safe"]["risk_pct"],
                    name="Safe", nbinsx=20,
                    marker_color="rgba(0,200,83,0.6)",
                    marker_line=dict(color="#00c853", width=1),
                ))
                hist.add_trace(go.Histogram(
                    x=df[df["result"] == "Phishing"]["risk_pct"],
                    name="Phishing", nbinsx=20,
                    marker_color="rgba(255,23,68,0.6)",
                    marker_line=dict(color="#ff1744", width=1),
                ))
                hist.update_layout(title="Risk Score Distribution",
                                   barmode="overlay", height=320,
                                   xaxis_title="Risk Score (%)",
                                   yaxis_title="Count",
                                   legend=dict(orientation="h", y=1.12),
                                   **PLOTLY_LAYOUT)
                hist.update_xaxes(gridcolor="rgba(0,212,255,0.06)")
                hist.update_yaxes(gridcolor="rgba(0,212,255,0.06)")
                st.plotly_chart(hist, use_container_width=True,
                                config={"displayModeBar": False})

            # Line — Risk score over time
            with c4:
                df_sorted = df.sort_values("timestamp")
                line = go.Figure()
                line.add_trace(go.Scatter(
                    x=df_sorted["timestamp"], y=df_sorted["risk_pct"],
                    mode="lines+markers",
                    line=dict(color="#00d4ff", width=2),
                    marker=dict(
                        color=["#ff1744" if r == "Phishing" else "#00c853"
                               for r in df_sorted["result"]],
                        size=7, line=dict(color="#090e1a", width=1),
                    ),
                    name="Risk Score",
                    hovertemplate="<b>%{x}</b><br>Risk: %{y}%<extra></extra>",
                ))
                line.add_hline(y=50, line_dash="dot",
                               line_color="rgba(255,171,0,0.5)",
                               annotation_text="Threshold 50%",
                               annotation_font_color="#ffab00")
                line.update_layout(title="Risk Score Over Time", height=320,
                                   xaxis_title="Time", yaxis_title="Risk (%)",
                                   **PLOTLY_LAYOUT)
                line.update_xaxes(gridcolor="rgba(0,212,255,0.06)")
                line.update_yaxes(gridcolor="rgba(0,212,255,0.06)", range=[0, 105])
                st.plotly_chart(line, use_container_width=True,
                                config={"displayModeBar": False})

            # ── Row 3: Hourly heatmap + Risk bucket bar ──────────────────
            c5, c6 = st.columns(2)

            # Heatmap — scans per hour × result
            with c5:
                heat_data = df.groupby(["hour", "result"]).size().reset_index(name="count")
                pivot = heat_data.pivot(index="result", columns="hour", values="count").fillna(0)
                hmap = go.Figure(go.Heatmap(
                    z=pivot.values,
                    x=[f"{h:02d}:00" for h in pivot.columns],
                    y=pivot.index.tolist(),
                    colorscale=[[0, "#0d1527"], [0.5, "#00d4ff"], [1, "#ff1744"]],
                    showscale=True,
                    hoverongaps=False,
                ))
                hmap.update_layout(title="Scans by Hour of Day", height=280,
                                   xaxis_title="Hour", **PLOTLY_LAYOUT)
                st.plotly_chart(hmap, use_container_width=True,
                                config={"displayModeBar": False})

            # Grouped bar — Risk buckets
            with c6:
                bins   = [0, 25, 50, 75, 100]
                labels = ["Low (0-25%)", "Medium (25-50%)",
                          "High (50-75%)", "Critical (75-100%)"]
                df["bucket"] = pd.cut(df["risk_pct"], bins=bins,
                                      labels=labels, include_lowest=True)
                bucket_counts = df.groupby(["bucket", "result"]).size().reset_index(name="count")
                bcolors = {"Safe": "#00c853", "Phishing": "#ff1744"}
                bbar = go.Figure()
                for res in ["Safe", "Phishing"]:
                    sub = bucket_counts[bucket_counts["result"] == res]
                    bbar.add_trace(go.Bar(
                        x=sub["bucket"].astype(str), y=sub["count"],
                        name=res, marker_color=bcolors[res], opacity=0.85,
                    ))
                bbar.update_layout(title="Risk Bucket Breakdown", barmode="group",
                                   height=280, xaxis_title="Risk Bucket",
                                   yaxis_title="Count",
                                   legend=dict(orientation="h", y=1.15),
                                   **PLOTLY_LAYOUT)
                bbar.update_xaxes(gridcolor="rgba(0,212,255,0.06)",
                                  tickfont=dict(size=10))
                bbar.update_yaxes(gridcolor="rgba(0,212,255,0.06)")
                st.plotly_chart(bbar, use_container_width=True,
                                config={"displayModeBar": False})

            # ── Key Insights ─────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">🧠 Key Insights</div>',
                        unsafe_allow_html=True)
            i1, i2, i3, i4 = st.columns(4)
            phish_rate = phish_n / len(df) * 100 if len(df) else 0
            peak_hour  = int(df["hour"].value_counts().idxmax()) if len(df) else 0
            max_risk   = df["risk_pct"].max()
            avg_phish_risk = df[df["result"] == "Phishing"]["risk_pct"].mean() if phish_n else 0
            i1.metric("Phishing Rate",         f"{round(phish_rate, 1)}%")
            i2.metric("Peak Scan Hour",         f"{peak_hour:02d}:00")
            i3.metric("Highest Risk Score",     f"{round(max_risk, 1)}%")
            i4.metric("Avg Phishing Risk",      f"{round(avg_phish_risk, 1)}%")

    # ================================================================
    # TAB 3 — IMPORT & ANALYZE
    # ================================================================
    with tab_import:
        st.markdown("""
        <div style='color:#8899aa; font-size:14px; margin-bottom:20px'>
            Upload a log file (CSV, JSON, or TXT) containing URLs or messages.
            The ML model will analyse each entry and generate a full threat report.
        </div>
        """, unsafe_allow_html=True)

        # Format guide
        with st.expander("📖 Expected file formats"):
            st.markdown("""
| Format | Required column / structure |
|--------|----------------------------|
| **CSV** | Must have a column named `content`, `url`, `message`, or `text` |
| **JSON** | Array of objects with a `content`, `url`, `message`, or `text` key |
| **TXT**  | One URL or message per line |
            """)

        uploaded = st.file_uploader(
            "Drop your log file here",
            type=["csv", "json", "txt"],
            key="file_upload",
        )

        if uploaded is not None:
            # ── Parse uploaded file ───────────────────────────────────────
            try:
                ext = uploaded.name.rsplit(".", 1)[-1].lower()

                if ext == "csv":
                    raw_df = pd.read_csv(uploaded)
                    # Try to find the content column
                    col_candidates = [c for c in raw_df.columns
                                      if c.lower() in ("content", "url", "message", "text")]
                    if not col_candidates:
                        st.error("CSV must have a column named: content, url, message, or text")
                        st.stop()
                    content_col = col_candidates[0]
                    items = raw_df[content_col].dropna().astype(str).tolist()

                elif ext == "json":
                    data = uploaded.read().decode("utf-8")
                    records = pd.read_json(io.StringIO(data))
                    col_candidates = [c for c in records.columns
                                      if c.lower() in ("content", "url", "message", "text")]
                    if not col_candidates:
                        st.error("JSON objects must have a key named: content, url, message, or text")
                        st.stop()
                    items = records[col_candidates[0]].dropna().astype(str).tolist()

                elif ext == "txt":
                    text = uploaded.read().decode("utf-8", errors="ignore")
                    items = [ln.strip() for ln in text.splitlines() if ln.strip()]

                else:
                    st.error("Unsupported format.")
                    st.stop()

            except Exception as e:
                st.error(f"Could not parse file: {e}")
                st.stop()

            st.success(f"✅ Loaded **{len(items)}** entries from `{uploaded.name}`")

            # ── Run ML on each entry ──────────────────────────────────────
            if st.button("🔎 Analyse All Entries", key="batch_analyse"):
                results = []
                prog = st.progress(0)
                status_txt = st.empty()

                for i, item in enumerate(items):
                    res, score = predict(model, item)
                    results.append({
                        "Entry #": i + 1,
                        "Content": item,
                        "Result": res,
                        "Risk Score (%)": round(score * 100, 2),
                    })
                    prog.progress((i + 1) / len(items))
                    status_txt.markdown(
                        f"<span style='color:#8899aa;font-size:13px'>"
                        f"Analysing {i+1}/{len(items)} ...</span>",
                        unsafe_allow_html=True,
                    )

                prog.empty()
                status_txt.empty()
                st.session_state["import_results"] = results

            # ── Show results if analysis was run ──────────────────────────
            if "import_results" in st.session_state:
                res_df = pd.DataFrame(st.session_state["import_results"])

                # Summary metrics
                total_imp   = len(res_df)
                phish_imp   = len(res_df[res_df["Result"] == "Phishing"])
                safe_imp    = total_imp - phish_imp
                avg_risk_imp = res_df["Risk Score (%)"].mean()

                st.markdown("<br>", unsafe_allow_html=True)
                mi1, mi2, mi3, mi4 = st.columns(4)
                mi1.metric("Total Entries",     total_imp)
                mi2.metric("Phishing Found",    phish_imp)
                mi3.metric("Safe",              safe_imp)
                mi4.metric("Avg Risk",          f"{round(avg_risk_imp, 1)}%")

                st.markdown("<br>", unsafe_allow_html=True)

                # Styled results table
                styled_imp = (
                    res_df.style
                    .applymap(style_result_row, subset=["Result"])
                    .applymap(style_risk_row,   subset=["Risk Score (%)"])
                    .set_properties(**{"background-color": "rgba(13,21,39,0.6)",
                                       "color": "#c8d6e5", "font-size": "13px"})
                    .set_table_styles([{"selector": "thead th",
                                        "props": [("background-color", "#0d1527"),
                                                  ("color", "#00d4ff"),
                                                  ("font-weight", "600")]}])
                    .format({"Risk Score (%)": "{:.2f}"})
                )
                st.dataframe(styled_imp, use_container_width=True, height=340)

                # ── Charts for imported data ──────────────────────────────
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-header">📈 Import Analysis Charts</div>',
                            unsafe_allow_html=True)

                PLOTLY_IMP = dict(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#8899aa", family="Inter"),
                    margin=dict(l=30, r=20, t=50, b=30),
                )

                ic1, ic2, ic3 = st.columns(3)

                # Donut
                with ic1:
                    imp_donut = go.Figure(go.Pie(
                        labels=["Safe", "Phishing"],
                        values=[safe_imp, phish_imp],
                        hole=0.6,
                        marker=dict(colors=["#00c853", "#ff1744"],
                                    line=dict(color="#090e1a", width=3)),
                        textinfo="label+percent",
                        textfont=dict(color="#c8d6e5", size=12),
                    ))
                    imp_donut.add_annotation(
                        text=f"<b>{total_imp}</b><br>Entries",
                        x=0.5, y=0.5, showarrow=False,
                        font=dict(size=16, color="#00d4ff"),
                    )
                    imp_donut.update_layout(title="Threat Distribution",
                                            height=300, showlegend=False,
                                            **PLOTLY_IMP)
                    st.plotly_chart(imp_donut, use_container_width=True,
                                    config={"displayModeBar": False})

                # Risk histogram
                with ic2:
                    imp_hist = go.Figure()
                    for label, col in [("Safe", "#00c853"), ("Phishing", "#ff1744")]:
                        sub = res_df[res_df["Result"] == label]["Risk Score (%)"]
                        imp_hist.add_trace(go.Histogram(
                            x=sub, name=label, nbinsx=15,
                            marker_color=col.replace(")", ",0.6)").replace("rgb", "rgba")
                                if col.startswith("rgb") else col + "99",
                            marker_line=dict(color=col, width=1),
                        ))
                    imp_hist.update_layout(title="Risk Score Spread", barmode="overlay",
                                           height=300, xaxis_title="Risk (%)",
                                           yaxis_title="Count",
                                           legend=dict(orientation="h", y=1.15),
                                           **PLOTLY_IMP)
                    imp_hist.update_xaxes(gridcolor="rgba(0,212,255,0.06)")
                    imp_hist.update_yaxes(gridcolor="rgba(0,212,255,0.06)")
                    st.plotly_chart(imp_hist, use_container_width=True,
                                    config={"displayModeBar": False})

                # Risk per entry line
                with ic3:
                    imp_line = go.Figure()
                    imp_line.add_trace(go.Scatter(
                        x=res_df["Entry #"], y=res_df["Risk Score (%)"],
                        mode="lines+markers",
                        line=dict(color="#00d4ff", width=1.5),
                        marker=dict(
                            color=["#ff1744" if r == "Phishing" else "#00c853"
                                   for r in res_df["Result"]],
                            size=6,
                        ),
                        hovertemplate="Entry %{x}<br>Risk: %{y}%<extra></extra>",
                    ))
                    imp_line.add_hline(y=50, line_dash="dot",
                                       line_color="rgba(255,171,0,0.5)")
                    imp_line.update_layout(title="Risk per Entry", height=300,
                                           xaxis_title="Entry #",
                                           yaxis_title="Risk (%)",
                                           **PLOTLY_IMP)
                    imp_line.update_xaxes(gridcolor="rgba(0,212,255,0.06)")
                    imp_line.update_yaxes(gridcolor="rgba(0,212,255,0.06)", range=[0, 105])
                    st.plotly_chart(imp_line, use_container_width=True,
                                    config={"displayModeBar": False})

                # ── Export import results ─────────────────────────────────
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Export import analysis results:**")
                ex1, ex2, ex3 = st.columns(3)

                csv_imp = io.StringIO()
                res_df.to_csv(csv_imp, index=False)
                ex1.download_button(
                    "📥 Download CSV",
                    data=csv_imp.getvalue(),
                    file_name=f"import_analysis_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv", key="dl_imp_csv",
                )
                ex2.download_button(
                    "📥 Download JSON",
                    data=res_df.to_json(orient="records", indent=2),
                    file_name=f"import_analysis_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json", key="dl_imp_json",
                )
                imp_lines = [
                    f"Entry {row['Entry #']} | [{row['Result'].upper()}] "
                    f"Risk={row['Risk Score (%)']}% | {row['Content']}"
                    for _, row in res_df.iterrows()
                ]
                ex3.download_button(
                    "📥 Download TXT",
                    data="\n".join(imp_lines),
                    file_name=f"import_analysis_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain", key="dl_imp_txt",
                )

    # ================================================================
    # TAB 4 — EMAIL MONITOR
    # ================================================================
    with tab_monitor:
        render_email_monitor_tab(model)

    # ================================================================
    # TAB 5 — INBOX SCANNER (manual email paste)
    # ================================================================
    with tab_inbox:
        render_inbox_scanner_tab(model)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align:center; color:#556677; font-size:12px; padding:12px 0'>
        PhishGuard AI · Built with Streamlit · scikit-learn · SQLite
        · <span style='color:#00d4ff'>For Educational &amp; Security Research Use Only</span>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# EMAIL MONITOR TAB
# =============================================================================

def render_email_monitor_tab(model) -> None:
    """Email Monitor configuration, controls, live stats, and results."""
    st.markdown("""
    <div style='color:#8899aa; font-size:14px; margin-bottom:20px'>
        Configure your IMAP inbox credentials below. PhishGuard will automatically
        poll your inbox, run every email through the ML model, and send you an
        <b style='color:#00d4ff'>instant alert email</b> whenever phishing is detected.
    </div>
    """, unsafe_allow_html=True)

    # ── Configuration Form ────────────────────────────────────────
    with st.expander("⚙️  Email & IMAP / SMTP Configuration", expanded=True):
        st.markdown("""
        <div style='background:rgba(255,171,0,0.07);border:1px solid rgba(255,171,0,0.3);
                    border-radius:8px;padding:10px 14px;margin-bottom:12px;
                    color:#ffcc02;font-size:13px'>
            ⚠️ <b>Security tip:</b> Always use an <b>App Password</b> (not your real password).
            For Gmail: Settings → Security → 2FA → App Passwords.
        </div>
        """, unsafe_allow_html=True)

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("**📥 IMAP Settings (Inbox to Monitor)**")
            imap_host  = st.text_input("IMAP Host",     value=st.session_state.get("em_imap_host",  "imap.gmail.com"),  key="em_imap_host")
            imap_port  = st.number_input("IMAP Port",   value=st.session_state.get("em_imap_port",  993), key="em_imap_port", step=1)
            imap_user  = st.text_input("IMAP Email",    value=st.session_state.get("em_imap_user",  ""), key="em_imap_user", placeholder="yourname@gmail.com")
            imap_pass  = st.text_input("IMAP App Password", value=st.session_state.get("em_imap_pass", ""), key="em_imap_pass", type="password", placeholder="App password")
            imap_folder= st.text_input("Folder",        value=st.session_state.get("em_imap_folder","INBOX"), key="em_imap_folder")
            poll_int   = st.slider("Poll Interval (seconds)", 30, 600, value=st.session_state.get("em_poll", 60), step=30, key="em_poll")

        with col_b:
            st.markdown("**📤 SMTP Settings (Alert Sender)**")
            smtp_host  = st.text_input("SMTP Host",     value=st.session_state.get("em_smtp_host",  "smtp.gmail.com"), key="em_smtp_host")
            smtp_port  = st.number_input("SMTP Port",   value=st.session_state.get("em_smtp_port",  587), key="em_smtp_port", step=1)
            smtp_user  = st.text_input("SMTP Email",    value=st.session_state.get("em_smtp_user",  ""), key="em_smtp_user", placeholder="sender@gmail.com")
            smtp_pass  = st.text_input("SMTP App Password", value=st.session_state.get("em_smtp_pass", ""), key="em_smtp_pass", type="password", placeholder="App password")
            alert_email = st.text_input("Alert Send-To", value=st.session_state.get("em_alert_email", ""), key="em_alert_email", placeholder="alerts@yourdomain.com")
            threshold  = st.slider("Alert Threshold (%)", 30, 95, value=st.session_state.get("em_threshold", 50), key="em_threshold",
                                   help="Send alert only when risk score ≥ this value")

    # ── Controls ──────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    ctrl1, ctrl2, ctrl3 = st.columns(3)

    monitor = get_monitor()
    is_running = monitor is not None and monitor.is_running()

    with ctrl1:
        if st.button("▶️  Start Monitoring", key="mon_start", disabled=is_running):
            if not imap_user or not imap_pass:
                st.error("Please enter your IMAP email and password.")
            else:
                cfg = EmailMonitorConfig(
                    imap_host=imap_host,   imap_port=int(imap_port),
                    imap_user=imap_user,   imap_password=imap_pass,
                    imap_folder=imap_folder, poll_interval=int(poll_int),
                    smtp_host=smtp_host,   smtp_port=int(smtp_port),
                    smtp_user=smtp_user,   smtp_password=smtp_pass,
                    alert_email=alert_email,
                    alert_threshold=threshold / 100.0,
                )
                start_monitor(cfg, lambda t: predict(model, t))
                st.success("✅ Email monitor started! Checking inbox every "
                           f"{poll_int}s.")
                st.rerun()

    with ctrl2:
        if st.button("⏹  Stop Monitoring", key="mon_stop", disabled=not is_running):
            stop_monitor()
            st.warning("Monitor stopped.")
            st.rerun()

    with ctrl3:
        if st.button("🔄 Refresh Results", key="mon_refresh"):
            st.rerun()

    # ── Status banner ─────────────────────────────────────────────
    if is_running:
        stats = monitor.stats
        st.markdown(f"""
        <div style='background:rgba(0,200,83,0.08);border:1px solid rgba(0,200,83,0.4);
                    border-radius:10px;padding:14px 20px;margin:12px 0;
                    display:flex;gap:40px;align-items:center'>
            <span style='font-size:22px'>🟢</span>
            <span style='color:#69f0ae;font-weight:700;font-size:15px'>Monitor ACTIVE</span>
            <span style='color:#8899aa;font-size:13px'>
                Polling every {poll_int}s &nbsp;|&nbsp;
                Total scanned: <b style='color:#00d4ff'>{stats['total']}</b> &nbsp;|&nbsp;
                Phishing found: <b style='color:#ff5252'>{stats['phishing']}</b> &nbsp;|&nbsp;
                Alerts sent: <b style='color:#ffab00'>{stats['alerts_sent']}</b>
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background:rgba(255,23,68,0.06);border:1px solid rgba(255,23,68,0.3);
                    border-radius:10px;padding:14px 20px;margin:12px 0'>
            <span style='font-size:22px'>🔴</span>
            <span style='color:#ff8a80;font-weight:700;font-size:15px;
                         margin-left:10px'>Monitor INACTIVE</span>
        </div>
        """, unsafe_allow_html=True)

    # ── Scanned emails table ───────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📋 Inbox Scan Results</div>',
                unsafe_allow_html=True)

    init_email_scan_table()
    email_rows = fetch_email_scans()

    if not email_rows:
        st.info("No inbox emails scanned yet. Start the monitor or run a manual scan.")
    else:
        em_df = pd.DataFrame(email_rows)

        # Summary metrics
        em1, em2, em3, em4 = st.columns(4)
        total_em    = len(em_df)
        phish_em    = len(em_df[em_df["result"] == "Phishing"])
        safe_em     = total_em - phish_em
        alerts_em   = em_df["alert_sent"].sum()
        em1.metric("Emails Scanned",  total_em)
        em2.metric("Phishing Found",  phish_em)
        em3.metric("Safe",            safe_em)
        em4.metric("Alerts Sent",     int(alerts_em))

        st.markdown("<br>", unsafe_allow_html=True)

        # Style and show
        display_em = em_df.copy()
        display_em["risk_score"] = display_em["risk_score"].apply(lambda x: round(x * 100, 1))
        display_em["alert_sent"] = display_em["alert_sent"].apply(lambda x: "✅ Sent" if x else "—")
        display_em.rename(columns={
            "scanned_at": "Scanned At", "sender": "From", "subject": "Subject",
            "body_preview": "Preview", "result": "Result",
            "risk_score": "Risk %", "alert_sent": "Alert"
        }, inplace=True)
        display_em.drop(columns=["id"], inplace=True)

        styled_em = (
            display_em.style
            .applymap(style_result_row, subset=["Result"])
            .applymap(style_risk_row,   subset=["Risk %"])
            .set_properties(**{"background-color": "rgba(13,21,39,0.6)",
                               "color": "#c8d6e5", "font-size": "13px"})
            .set_table_styles([{"selector": "thead th",
                                "props": [("background-color", "#0d1527"),
                                          ("color", "#00d4ff"), ("font-weight", "600"),
                                          ("font-size", "12px")]}])
            .format({"Risk %": "{:.1f}"})
        )
        st.dataframe(styled_em, use_container_width=True, height=350)

        # Chart — phishing vs safe in inbox
        st.markdown("<br>", unsafe_allow_html=True)
        pie_col, bar_col = st.columns(2)

        PLOTLY_EM = dict(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8899aa", family="Inter"),
            margin=dict(l=20, r=20, t=50, b=20),
        )

        with pie_col:
            pie = go.Figure(go.Pie(
                labels=["Safe", "Phishing"],
                values=[safe_em, phish_em],
                hole=0.6,
                marker=dict(colors=["#00c853", "#ff1744"],
                            line=dict(color="#090e1a", width=3)),
                textinfo="label+percent",
                textfont=dict(color="#c8d6e5", size=12),
            ))
            pie.add_annotation(text=f"<b>{total_em}</b><br>Emails",
                               x=0.5, y=0.5, showarrow=False,
                               font=dict(size=16, color="#00d4ff"))
            pie.update_layout(title="Inbox Threat Distribution",
                              height=280, showlegend=True,
                              legend=dict(orientation="h", y=-0.05), **PLOTLY_EM)
            st.plotly_chart(pie, use_container_width=True, config={"displayModeBar": False})

        with bar_col:
            em_df["risk_pct"] = em_df["risk_score"] * 100
            em_df_sorted = em_df.sort_values("scanned_at")
            scat = go.Figure()
            scat.add_trace(go.Scatter(
                x=list(range(len(em_df_sorted))),
                y=em_df_sorted["risk_pct"].tolist(),
                mode="lines+markers",
                line=dict(color="#00d4ff", width=1.5),
                marker=dict(
                    color=["#ff1744" if r == "Phishing" else "#00c853"
                           for r in em_df_sorted["result"]],
                    size=7,
                ),
                hovertemplate="Email %{x}<br>Risk: %{y:.1f}%<extra></extra>",
            ))
            scat.add_hline(y=50, line_dash="dot",
                           line_color="rgba(255,171,0,0.5)",
                           annotation_text="Threshold 50%",
                           annotation_font_color="#ffab00")
            scat.update_layout(title="Inbox Risk Scores Over Time",
                               height=280, xaxis_title="Email #",
                               yaxis_title="Risk (%)",
                               **PLOTLY_EM)
            scat.update_yaxes(range=[0, 105], gridcolor="rgba(0,212,255,0.06)")
            scat.update_xaxes(gridcolor="rgba(0,212,255,0.06)")
            st.plotly_chart(scat, use_container_width=True, config={"displayModeBar": False})

        # Export
        st.markdown("**Export inbox scan log:**")
        exc1, exc2 = st.columns(2)
        csv_em = io.StringIO()
        em_df.to_csv(csv_em, index=False)
        exc1.download_button("📥 Download CSV", data=csv_em.getvalue(),
                             file_name=f"inbox_scan_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                             mime="text/csv", key="dl_em_csv")
        exc2.download_button("📥 Download JSON",
                             data=em_df.to_json(orient="records", indent=2),
                             file_name=f"inbox_scan_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                             mime="application/json", key="dl_em_json")


# =============================================================================
# INBOX SCANNER TAB  (manual email paste + instant analysis)
# =============================================================================

def render_inbox_scanner_tab(model) -> None:
    """Let the user paste a raw email and get instant phishing analysis."""
    st.markdown("""
    <div style='color:#8899aa; font-size:14px; margin-bottom:20px'>
        Paste the <b style='color:#00d4ff'>full raw email content</b> (headers + body) below
        and run the ML model instantly. Useful for scanning suspicious emails you
        received without setting up automated IMAP monitoring.
    </div>
    """, unsafe_allow_html=True)

    raw_email = st.text_area(
        label="Paste email content here (headers + body):",
        placeholder=(
            "From: suspicious@phish.tk\n"
            "Subject: URGENT: Your account is suspended!\n\n"
            "Dear user, click here to verify:\n"
            "http://paypal-secure-verify.xyz/validate?token=abc123\n"
        ),
        height=260,
        key="inbox_scanner_input",
    )

    # Optional: send alert on result
    send_col, _ = st.columns([2, 3])
    with send_col:
        alert_on_phish = st.checkbox("📧 Send alert email if phishing detected",
                                     value=False, key="inbox_send_alert")

    if st.button("🔎 Scan This Email", key="inbox_scan_btn"):
        if not raw_email.strip():
            st.warning("⚠️ Please paste an email to scan.")
        else:
            with st.spinner("🔄 Analysing email ..."):
                result, risk_score = predict(model, raw_email)

            # Show result
            render_result_alert(result, risk_score, raw_email)

            # Gauge
            fig = render_gauge(risk_score)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

            # Feature breakdown
            feats = extract_features(raw_email)
            if feats.get("risk_flags"):
                st.markdown("**🚩 Threat Indicators:**")
                for flag in feats["risk_flags"]:
                    st.markdown(
                        f"<div style='background:rgba(255,23,68,0.08);"
                        f"border-left:3px solid #ff1744;padding:6px 12px;"
                        f"border-radius:4px;margin:4px 0;color:#ff8a80;"
                        f"font-size:13px'>⚠️ {flag}</div>",
                        unsafe_allow_html=True,
                    )

            # Extract URLs
            import re as _re
            urls_found = _re.findall(r"https?://[^\s\"'<>)\]}{,]+", raw_email)
            if urls_found:
                st.markdown("**🔗 URLs Found in Email:**")
                for url in urls_found[:15]:
                    color = "#ff5252" if result == "Phishing" else "#69f0ae"
                    st.markdown(
                        f"<div style='font-family:monospace;font-size:12px;"
                        f"color:{color};padding:3px 0'>{url}</div>",
                        unsafe_allow_html=True,
                    )

            # Alert sender
            if alert_on_phish and result == "Phishing":
                # Build a temporary cfg from monitor settings stored in session_state
                alert_cfg = EmailMonitorConfig(
                    smtp_host     = st.session_state.get("em_smtp_host",  "smtp.gmail.com"),
                    smtp_port     = int(st.session_state.get("em_smtp_port", 587)),
                    smtp_user     = st.session_state.get("em_smtp_user",  ""),
                    smtp_password = st.session_state.get("em_smtp_pass",  ""),
                    alert_email   = st.session_state.get("em_alert_email", ""),
                )
                if alert_cfg.smtp_user and alert_cfg.alert_email:
                    sent = send_alert_email(
                        alert_cfg,
                        "Manual Scan",
                        "(Manual inbox scan)",
                        raw_email[:500],
                        risk_score,
                        urls_found,
                    )
                    if sent:
                        st.success(f"✅ Alert email sent to {alert_cfg.alert_email}")
                    else:
                        st.error("Failed to send alert. Check SMTP settings in Email Monitor tab.")
                else:
                    st.warning("Configure SMTP settings in the 📧 Email Monitor tab first.")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    main()

