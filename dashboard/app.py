# dashboard/app.py
# ============================================================
# ClinicalGuard AI — Streamlit Dashboard
#
# Real-time clinical AI safety monitoring interface.
#
# Sections:
#   HEADER       → Live status bar (Arize, Gemini, Monitoring: LIVE)
#   SECTION 1    → Metrics row (predictions, alerts, critical, confidence)
#   SECTION 2    → Confidence trend chart with warning threshold line
#   SECTION 3    → Active alerts feed (color-coded severity cards)
#   SECTION 4    → Demo controls sidebar (stream, drift, clear)
#   SECTION 5    → Natural language query box (Gemini powered)
#   SECTION 6    → Full audit log table (sortable, filterable)
#
# Polls the FastAPI backend every 3 seconds via st.rerun().
# ============================================================

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import requests
import streamlit as st

# ─── Page config MUST be the very first Streamlit call ─────────────────────────
st.set_page_config(
    page_title="ClinicalGuard AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": "https://github.com/your-org/clinicalguard-ai",
        "Report a bug": "https://github.com/your-org/clinicalguard-ai/issues",
        "About": "ClinicalGuard AI — Real-time AI Safety Monitor for Healthcare",
    },
)

# ─── Configuration ──────────────────────────────────────────────────────────────
import os
from dotenv import load_dotenv
load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
POLL_INTERVAL = 3       # seconds between auto-refresh
CONFIDENCE_THRESHOLD = 0.6   # dashed red line on chart

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary: #0a0f1e;
    --bg-card: #111827;
    --bg-card-hover: #1a2235;
    --accent-blue: #3b82f6;
    --accent-cyan: #06b6d4;
    --accent-green: #10b981;
    --accent-yellow: #f59e0b;
    --accent-orange: #f97316;
    --accent-red: #ef4444;
    --accent-purple: #8b5cf6;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #475569;
    --border: #1e293b;
    --border-active: #3b82f6;
    --gradient-main: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    --gradient-danger: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);
    --gradient-warning: linear-gradient(135deg, #f97316 0%, #c2410c 100%);
    --shadow-card: 0 4px 24px rgba(0,0,0,0.4);
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* ── Main container ── */
.block-container {
    padding: 1.5rem 2rem 3rem 2rem !important;
    max-width: 1600px !important;
}

/* ── Header banner ── */
.cg-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    border: 1px solid #312e81;
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 8px 32px rgba(99, 102, 241, 0.15);
}
.cg-title {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #818cf8, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1;
}
.cg-subtitle {
    color: var(--text-secondary);
    font-size: 0.9rem;
    margin-top: 0.3rem;
}
.cg-status-bar {
    display: flex;
    gap: 1.25rem;
    align-items: center;
}
.status-pill {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 999px;
    padding: 0.35rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 500;
}
.dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.dot-green { background: #10b981; box-shadow: 0 0 8px #10b981; }
.dot-red   { background: #ef4444; box-shadow: 0 0 8px #ef4444; }
.dot-pulse {
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
    animation: pulse 1.5s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.5; transform: scale(1.4); }
}

/* ── Metric cards ── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    transition: border-color 0.2s, transform 0.2s;
    box-shadow: var(--shadow-card);
}
.metric-card:hover {
    border-color: var(--accent-blue);
    transform: translateY(-2px);
}
.metric-value {
    font-size: 2.4rem;
    font-weight: 700;
    line-height: 1.1;
    margin-bottom: 0.3rem;
}
.metric-label {
    font-size: 0.78rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 500;
}
.metric-critical { color: #ef4444; }
.metric-warning  { color: #f97316; }
.metric-info     { color: #3b82f6; }
.metric-success  { color: #10b981; }

/* ── Alert cards ── */
.alert-card {
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
    border-left: 4px solid;
    background: var(--bg-card);
    transition: transform 0.15s, box-shadow 0.15s;
    cursor: default;
}
.alert-card:hover {
    transform: translateX(4px);
    box-shadow: var(--shadow-card);
}
.alert-critical { border-left-color: #ef4444; background: rgba(239,68,68,0.07); }
.alert-high     { border-left-color: #f97316; background: rgba(249,115,22,0.07); }
.alert-medium   { border-left-color: #f59e0b; background: rgba(245,158,11,0.07); }
.alert-low      { border-left-color: #64748b; background: rgba(100,116,139,0.07); }

.severity-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.badge-critical { background: rgba(239,68,68,0.25); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
.badge-high     { background: rgba(249,115,22,0.25); color: #fdba74; border: 1px solid rgba(249,115,22,0.4); }
.badge-medium   { background: rgba(245,158,11,0.25); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
.badge-low      { background: rgba(100,116,139,0.25); color: #94a3b8; border: 1px solid rgba(100,116,139,0.4); }

.alert-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
}
.alert-patient {
    font-weight: 600;
    font-size: 0.95rem;
}
.alert-time {
    color: var(--text-muted);
    font-size: 0.78rem;
    margin-left: auto;
}
.alert-explanation {
    color: var(--text-secondary);
    font-size: 0.85rem;
    line-height: 1.5;
    margin-bottom: 0.4rem;
}
.alert-action {
    color: #a5b4fc;
    font-size: 0.82rem;
    font-weight: 500;
}
.alert-action::before { content: "→ "; }

/* ── Section headers ── */
.section-header {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 1.5rem 0 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
    margin-left: 0.5rem;
}

/* ── NL Query box ── */
.nl-response {
    background: var(--bg-card);
    border: 1px solid var(--accent-blue);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: var(--text-primary);
    font-size: 0.9rem;
    line-height: 1.6;
    margin-top: 0.75rem;
    box-shadow: 0 0 20px rgba(59,130,246,0.1);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0c1120 !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.6rem;
    transition: all 0.2s;
}

/* ── Drift countdown bar ── */
.drift-active-banner {
    background: linear-gradient(90deg, rgba(239,68,68,0.15), rgba(249,115,22,0.15));
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.88rem;
    font-weight: 500;
    color: #fca5a5;
}

/* ── No-data state ── */
.empty-state {
    text-align: center;
    padding: 3rem;
    color: var(--text-muted);
    font-size: 0.9rem;
}
.empty-state-icon {
    font-size: 3rem;
    margin-bottom: 0.75rem;
}

/* ── Streamlit widget overrides ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }
div[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    border: 1px solid var(--border) !important;
}

/* ── Responsive ── */
@media (max-width: 768px) {
    .cg-header { flex-direction: column; gap: 1rem; }
    .metric-value { font-size: 1.8rem; }
}
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ──────────────────────────────────────────────────────────
def init_session_state():
    """Initialise all session state variables with safe defaults."""
    defaults = {
        "alerts": [],
        "confidence_history": [],
        "stream_running": False,
        "drift_active": False,
        "drift_remaining": 0,
        "last_refresh": 0.0,
        "nl_answer": "",
        "nl_question": "",
        "cleared_alert_ids": set(),
        "total_predictions": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ─── API Helpers ────────────────────────────────────────────────────────────────
def api_get(path: str, params: Optional[Dict] = None) -> Optional[Dict]:
    """GET request to the FastAPI backend. Returns parsed JSON or None."""
    try:
        r = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=8)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        return None  # Backend not running
    except Exception:
        return None


def api_post(path: str, body: Optional[Dict] = None) -> Optional[Dict]:
    """POST request to the FastAPI backend. Returns parsed JSON or None."""
    try:
        r = requests.post(f"{API_BASE_URL}{path}", json=body or {}, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        return None
    except Exception:
        return None


def get_health() -> Dict[str, Any]:
    """Fetch health status. Returns safe defaults on failure."""
    result = api_get("/health")
    if result is None:
        return {"status": "unreachable", "arize_connected": False, "gemini_connected": False}
    return result


def fetch_alerts(severity: Optional[str] = None, limit: int = 50) -> List[Dict]:
    """Fetch alerts from API, excluding cleared ones."""
    params = {"limit": limit}
    if severity:
        params["severity"] = severity
    result = api_get("/alerts", params=params)
    if not result:
        return st.session_state.alerts  # Return cached
    alerts = result.get("alerts", [])
    # Filter out manually cleared alerts
    alerts = [a for a in alerts if a.get("alert_id") not in st.session_state.cleared_alert_ids]
    return alerts


def fetch_metrics() -> Dict[str, Any]:
    """Fetch aggregate metrics from API."""
    return api_get("/metrics") or {
        "total_predictions": 0,
        "total_alerts": 0,
        "alerts_by_severity": {"Low": 0, "Medium": 0, "High": 0, "Critical": 0},
        "avg_confidence_score": 0.0,
        "avg_drift_score": 0.0,
    }


def fetch_stream_status() -> Dict[str, Any]:
    """Fetch stream and drift status."""
    return api_get("/stream-status") or {
        "stream_running": False,
        "drift_active": False,
        "drift_remaining_seconds": 0,
    }


# ─── Alert card renderer ────────────────────────────────────────────────────────
def render_alert_card(alert: Dict[str, Any]) -> None:
    """Render a single color-coded alert card."""
    severity = alert.get("severity", "Low")
    sev_lower = severity.lower()

    card_class = f"alert-{sev_lower}"
    badge_class = f"badge-{sev_lower}"

    patient_id = alert.get("patient_id", "Unknown")
    timestamp = alert.get("timestamp") or alert.get("created_at", "")
    if timestamp:
        try:
            dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            timestamp_str = dt.strftime("%H:%M:%S · %b %d")
        except Exception:
            timestamp_str = timestamp[:19]
    else:
        timestamp_str = "Unknown time"

    gemini = alert.get("gemini_explanation", {})
    explanation = gemini.get("explanation", alert.get("evaluation_notes", "No explanation available."))
    action = gemini.get("recommended_action", alert.get("recommended_action", ""))
    drift_score = alert.get("drift_report", {}).get("drift_score", 0.0)

    st.markdown(f"""
    <div class="alert-card {card_class}">
        <div class="alert-header">
            <span class="severity-badge {badge_class}">{severity}</span>
            <span class="alert-patient">Patient {patient_id}</span>
            <span class="alert-time">{timestamp_str} · PSI {drift_score:.3f}</span>
        </div>
        <div class="alert-explanation">{explanation}</div>
        {"<div class='alert-action'>" + action + "</div>" if action else ""}
    </div>
    """, unsafe_allow_html=True)


# ─── Confidence trend chart ──────────────────────────────────────────────────────
def render_confidence_chart(alerts: List[Dict]) -> None:
    """
    Build and render a Plotly line chart showing the last 20 predictions'
    confidence scores with a red dashed warning threshold at 0.6.
    """
    # Extract confidence scores from recent alerts + any ok-status predictions
    scores = []
    labels = []

    for alert in reversed(alerts[:20]):
        conf = alert.get("prediction", {}).get("confidence_score")
        pid = alert.get("patient_id", "?")
        sev = alert.get("severity", "")
        if conf is not None:
            scores.append(float(conf))
            labels.append(f"P{pid[-4:] if len(str(pid)) >= 4 else pid}\n{sev or 'OK'}")

    # Pad with session history if we have fewer than 20 data points
    for s in st.session_state.confidence_history:
        if len(scores) < 20:
            scores.insert(0, s)
            labels.insert(0, "·")

    if not scores:
        st.markdown(
            '<div class="empty-state">'
            '<div class="empty-state-icon">📊</div>'
            'No prediction data yet. Start the patient stream to see live data.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    # Colour code by severity (red if below threshold)
    point_colors = [
        "#ef4444" if s < CONFIDENCE_THRESHOLD else "#3b82f6"
        for s in scores
    ]

    fig = go.Figure()

    # Main confidence line
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))),
        y=scores,
        mode="lines+markers",
        line=dict(color="#3b82f6", width=2.5, shape="spline"),
        marker=dict(size=8, color=point_colors, line=dict(width=1.5, color="white")),
        name="Confidence Score",
        hovertemplate="Score: %{y:.3f}<extra></extra>",
    ))

    # Warning threshold line
    fig.add_hline(
        y=CONFIDENCE_THRESHOLD,
        line_dash="dash",
        line_color="#ef4444",
        line_width=1.5,
        annotation_text="⚠ Warning threshold (0.6)",
        annotation_position="top right",
        annotation_font=dict(color="#ef4444", size=11),
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,1)",
        font=dict(family="Inter", color="#94a3b8"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=220,
        xaxis=dict(
            showgrid=False, showticklabels=False,
            zeroline=False, linecolor="#1e293b",
        ),
        yaxis=dict(
            range=[0, 1.05],
            showgrid=True,
            gridcolor="#1e293b",
            zeroline=False,
            tickformat=".1f",
        ),
        showlegend=False,
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ─── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar(health: Dict, stream_status: Dict) -> None:
    """Render the demo controls sidebar."""
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 1rem 0 1.5rem;">
            <div style="font-size:2.5rem">🏥</div>
            <div style="font-size:1.1rem; font-weight:700; 
                        background: linear-gradient(90deg, #818cf8, #06b6d4);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                ClinicalGuard AI
            </div>
            <div style="font-size:0.75rem; color:#475569; margin-top:0.2rem;">
                v1.0.0 · Hackathon Build
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🎮 Demo Controls")
        st.markdown("---")

        # ── Start / Stop Stream ──
        stream_running = stream_status.get("stream_running", False)
        if not stream_running:
            if st.button("▶ Start Patient Stream", type="primary", key="start_stream"):
                result = api_post("/start-stream")
                if result:
                    st.session_state.stream_running = True
                    st.success("Stream started!")
                else:
                    st.error("Cannot connect to backend.")
        else:
            if st.button("⏹ Stop Stream", key="stop_stream"):
                api_post("/stop-stream")
                st.session_state.stream_running = False
                st.info("Stream stopped.")

        st.markdown("---")

        # ── Simulate Drift ──
        drift_active = stream_status.get("drift_active", False)
        if drift_active:
            remaining = stream_status.get("drift_remaining_seconds", 0)
            st.markdown(f"""
            <div class="drift-active-banner">
                🔴 DRIFT ACTIVE — {remaining}s remaining
            </div>
            """, unsafe_allow_html=True)
            st.progress(max(0.0, min(1.0, remaining / 30.0)), text="Reverting in...")
        else:
            duration = st.slider(
                "Drift duration (seconds)",
                min_value=10, max_value=120, value=30, step=5,
                key="drift_duration",
            )
            if st.button("💥 Simulate Drift", type="secondary", key="sim_drift"):
                result = api_post("/simulate-drift", {"duration_seconds": duration})
                if result:
                    st.warning(f"⚡ Drift injected for {duration}s!")
                    st.session_state.drift_active = True
                else:
                    st.error("Cannot connect to backend.")

        st.markdown("---")

        # ── Clear alerts ──
        if st.button("🗑 Clear Display", key="clear_alerts"):
            current_ids = {a.get("alert_id") for a in st.session_state.alerts if a.get("alert_id")}
            st.session_state.cleared_alert_ids.update(current_ids)
            st.session_state.alerts = []
            st.info("Display cleared.")

        st.markdown("---")

        # ── Connection status ──
        st.markdown("### 🔌 Connections")
        arize_ok = health.get("arize_connected", False)
        gemini_ok = health.get("gemini_connected", False)
        firestore_ok = health.get("firestore_connected", False)

        for name, ok in [("Arize MCP", arize_ok), ("Gemini 2.5 Pro", gemini_ok), ("Firestore", firestore_ok)]:
            color = "#10b981" if ok else "#ef4444"
            icon = "●" if ok else "●"
            label = "Connected" if ok else "Local Mode"
            st.markdown(
                f'<div style="display:flex; align-items:center; gap:0.5rem; '
                f'margin:0.3rem 0; font-size:0.82rem;">'
                f'<span style="color:{color}">{icon}</span>'
                f'<span style="color:#94a3b8">{name}</span>'
                f'<span style="color:{color}; margin-left:auto; font-weight:500">{label}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ── Quick stats ──
        total_mem = len(st.session_state.alerts)
        st.markdown(f"""
        <div style="font-size:0.78rem; color:#475569; text-align:center;">
            {total_mem} alerts in session
        </div>
        """, unsafe_allow_html=True)

        # ── Auto-refresh toggle ──
        st.markdown("---")
        auto_refresh = st.checkbox("Auto-refresh (3s)", value=True, key="auto_refresh")
        return auto_refresh


# ─── Main Dashboard ──────────────────────────────────────────────────────────────
def main():
    # Fetch live data
    health = get_health()
    stream_status = fetch_stream_status()
    metrics = fetch_metrics()
    alerts = fetch_alerts(limit=50)

    # Update session state with fresh data
    if alerts:
        st.session_state.alerts = alerts

    # Update confidence history from latest alerts
    for a in alerts[:5]:
        conf = a.get("prediction", {}).get("confidence_score")
        if conf is not None and conf not in st.session_state.confidence_history[-5:]:
            st.session_state.confidence_history.append(float(conf))
            if len(st.session_state.confidence_history) > 100:
                st.session_state.confidence_history.pop(0)

    # ── Sidebar ──────────────────────────────────────────────────────────────────
    auto_refresh = render_sidebar(health, stream_status)

    # ── Header ───────────────────────────────────────────────────────────────────
    arize_ok = health.get("arize_connected", False)
    gemini_ok = health.get("gemini_connected", False)
    backend_ok = health.get("status") == "ok"

    st.markdown(f"""
    <div class="cg-header">
        <div>
            <div class="cg-title">🏥 ClinicalGuard AI</div>
            <div class="cg-subtitle">Real-time AI Safety Monitor for Healthcare</div>
        </div>
        <div class="cg-status-bar">
            <div class="status-pill">
                <span class="dot {'dot-green' if arize_ok else 'dot-red'}"></span>
                Arize {'Connected' if arize_ok else 'Local Mode'}
            </div>
            <div class="status-pill">
                <span class="dot {'dot-green' if gemini_ok else 'dot-red'}"></span>
                Gemini {'Active' if gemini_ok else 'Mock Mode'}
            </div>
            <div class="status-pill">
                <span class="dot dot-pulse"></span>
                Monitoring: LIVE
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Drift active banner ───────────────────────────────────────────────────────
    if stream_status.get("drift_active"):
        remaining = stream_status.get("drift_remaining_seconds", 0)
        st.markdown(f"""
        <div class="drift-active-banner">
            🔴 &nbsp; <strong>DRIFT INJECTION ACTIVE</strong> &nbsp;—&nbsp;
            Distribution shifted: age μ→72, severity μ→8 &nbsp;|&nbsp;
            Auto-reverting in <strong>{remaining}s</strong>
        </div>
        """, unsafe_allow_html=True)

    # ── SECTION 1 — Metrics Row ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Live Metrics</div>', unsafe_allow_html=True)

    total_pred = metrics.get("total_predictions", 0)
    total_alerts_count = metrics.get("total_alerts", 0)
    sev = metrics.get("alerts_by_severity", {})
    critical_count = sev.get("Critical", 0)
    avg_conf = metrics.get("avg_confidence_score", 0.0)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        delta_str = f"+{total_pred}" if total_pred > 0 else "0"
        st.metric("Total Predictions", f"{total_pred:,}", delta=delta_str,
                  delta_color="normal")

    with col2:
        st.metric("Total Alerts", f"{total_alerts_count:,}",
                  delta=f"{total_alerts_count}" if total_alerts_count > 0 else "0",
                  delta_color="inverse" if total_alerts_count > 0 else "normal")

    with col3:
        label = "🔴 Critical Alerts" if critical_count > 0 else "Critical Alerts"
        st.metric(label, f"{critical_count}",
                  delta="Action required!" if critical_count > 0 else "None",
                  delta_color="inverse" if critical_count > 0 else "off")

    with col4:
        conf_pct = f"{avg_conf:.1%}"
        conf_delta = "⚠ Low" if avg_conf < CONFIDENCE_THRESHOLD else "Normal"
        st.metric("Avg Confidence", conf_pct,
                  delta=conf_delta,
                  delta_color="inverse" if avg_conf < CONFIDENCE_THRESHOLD else "normal")

    # ── SECTION 2 — Confidence Trend ─────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Confidence Trend (Last 20 Predictions)</div>',
                unsafe_allow_html=True)
    render_confidence_chart(st.session_state.alerts)

    # ── SECTION 3 & 5 — Split layout ─────────────────────────────────────────────
    left_col, right_col = st.columns([3, 2])

    with left_col:
        # ── SECTION 3 — Active Alerts Feed ───────────────────────────────────────
        recent_alerts = st.session_state.alerts[:10]

        st.markdown(
            f'<div class="section-header">🚨 Active Alerts Feed '
            f'<span style="color:#3b82f6; font-size:0.8rem; font-weight:400; '
            f'text-transform:none; letter-spacing:0;">({len(recent_alerts)} recent)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not recent_alerts:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-state-icon">✅</div>
                No drift alerts detected.<br>
                <small>Start the patient stream and click "Simulate Drift" to trigger an alert.</small>
            </div>
            """, unsafe_allow_html=True)
        else:
            for alert in recent_alerts:
                render_alert_card(alert)

    with right_col:
        # ── SECTION 5 — NL Query ─────────────────────────────────────────────────
        st.markdown('<div class="section-header">💬 Ask About Alerts (AI-Powered)</div>',
                    unsafe_allow_html=True)

        with st.form(key="nl_query_form", clear_on_submit=False):
            question = st.text_input(
                label="Natural language query",
                placeholder="Why was Patient 304's triage score flagged?",
                label_visibility="collapsed",
                key="nl_input",
            )
            submit = st.form_submit_button("Ask Gemini →", type="primary")

        if submit and question:
            with st.spinner("Gemini is thinking…"):
                result = api_post("/nl-query", {"question": question})
                if result:
                    st.session_state.nl_answer = result.get("answer", "No answer returned.")
                    st.session_state.nl_question = question
                else:
                    st.session_state.nl_answer = (
                        "Cannot reach the backend. Make sure the API server is running."
                    )

        if st.session_state.nl_answer:
            st.markdown(f"""
            <div class="nl-response">
                <div style="font-size:0.72rem; color:#475569; margin-bottom:0.4rem; 
                            text-transform:uppercase; letter-spacing:0.08em;">
                    Gemini Response
                </div>
                {st.session_state.nl_answer}
            </div>
            """, unsafe_allow_html=True)

        # ── Severity breakdown mini-chart ─────────────────────────────────────────
        st.markdown('<div class="section-header">📉 Severity Breakdown</div>',
                    unsafe_allow_html=True)

        sev_data = metrics.get("alerts_by_severity", {})
        if any(sev_data.values()):
            sev_fig = go.Figure(go.Bar(
                x=list(sev_data.keys()),
                y=list(sev_data.values()),
                marker_color=["#64748b", "#f59e0b", "#f97316", "#ef4444"],
                text=list(sev_data.values()),
                textposition="outside",
                textfont=dict(color="#94a3b8", size=12),
            ))
            sev_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,1)",
                font=dict(family="Inter", color="#94a3b8"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=180,
                xaxis=dict(showgrid=False, linecolor="#1e293b"),
                yaxis=dict(showgrid=True, gridcolor="#1e293b", showticklabels=False),
                showlegend=False,
            )
            st.plotly_chart(sev_fig, use_container_width=True,
                            config={"displayModeBar": False})
        else:
            st.markdown(
                '<div class="empty-state" style="padding:1.5rem;">No alerts yet</div>',
                unsafe_allow_html=True,
            )

    # ── SECTION 6 — Full Audit Log Table ─────────────────────────────────────────
    st.markdown('<div class="section-header">📋 Full Audit Log</div>', unsafe_allow_html=True)

    severity_filter = st.selectbox(
        "Filter by severity",
        options=["All", "Critical", "High", "Medium", "Low"],
        index=0,
        key="audit_severity_filter",
        label_visibility="collapsed",
    )

    filtered_alerts = st.session_state.alerts
    if severity_filter != "All":
        filtered_alerts = [a for a in filtered_alerts if a.get("severity") == severity_filter]

    if filtered_alerts:
        # Build a flat table for display
        import pandas as pd
        rows = []
        for a in filtered_alerts:
            gemini_ex = a.get("gemini_explanation", {})
            rows.append({
                "Time": (a.get("timestamp") or a.get("created_at", ""))[:19].replace("T", " "),
                "Patient ID": a.get("patient_id", ""),
                "Severity": a.get("severity", ""),
                "Drift Score (PSI)": round(
                    float(a.get("drift_report", {}).get("drift_score", 0.0)), 4
                ),
                "Confidence": round(
                    float(a.get("prediction", {}).get("confidence_score", 0.0)), 3
                ),
                "Explanation": (gemini_ex.get("explanation") or a.get("evaluation_notes", ""))[:120],
                "Action": (gemini_ex.get("recommended_action") or a.get("recommended_action", ""))[:80],
            })

        df = pd.DataFrame(rows)

        # Colour the severity column
        def color_severity(val):
            colors = {
                "Critical": "background-color: rgba(239,68,68,0.2); color: #fca5a5; font-weight:700",
                "High":     "background-color: rgba(249,115,22,0.2); color: #fdba74; font-weight:700",
                "Medium":   "background-color: rgba(245,158,11,0.2); color: #fcd34d; font-weight:700",
                "Low":      "background-color: rgba(100,116,139,0.2); color: #94a3b8; font-weight:700",
            }
            return colors.get(val, "")

        styled_df = df.style.applymap(color_severity, subset=["Severity"])

        st.dataframe(
            styled_df,
            use_container_width=True,
            height=400,
            column_config={
                "Drift Score (PSI)": st.column_config.NumberColumn(format="%.4f"),
                "Confidence": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=1.0, format="%.3f"
                ),
            },
        )
    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">📋</div>
            No audit records yet.
        </div>
        """, unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid #1e293b;
                text-align: center; color: #334155; font-size: 0.78rem;">
        ClinicalGuard AI · Google Cloud Rapid Agent Hackathon 2026 · Arize AI Partner Track<br>
        Built with ❤️ using Gemini 2.5 Pro + Arize MCP + Google Cloud
    </div>
    """, unsafe_allow_html=True)

    # ── Auto-refresh ──────────────────────────────────────────────────────────────
    if auto_refresh:
        time.sleep(POLL_INTERVAL)
        st.rerun()


# ─── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
