# app.py — Streamlit Dashboard
# =====================================================================
# User Activity Log Risk Intelligence System (UALRIS)
# =====================================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px

st.set_page_config(
    page_title="UALRIS — User Activity Log Risk Intelligence System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .main-header .badge {
        font-family: 'Space Mono', monospace;
        font-size: 0.65rem;
        background: rgba(0,245,160,0.15);
        color: #00f5a0;
        border: 1px solid rgba(0,245,160,0.3);
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        letter-spacing: 2px;
        text-transform: uppercase;
        display: inline-block;
        margin-bottom: 0.8rem;
    }
    .main-header h1 {
        font-family: 'Space Mono', monospace;
        color: #ffffff;
        font-size: 1.75rem;
        margin: 0 0 0.3rem;
        letter-spacing: -0.5px;
    }
    .main-header h1 span { color: #00f5a0; }
    .main-header p {
        color: rgba(255,255,255,0.45);
        margin: 0;
        font-size: 0.85rem;
        font-weight: 300;
    }

    .metric-card {
        background: #1a1a2e;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card .val {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        color: #00f5a0;
    }
    .metric-card .lbl {
        font-size: 0.72rem;
        color: rgba(255,255,255,0.4);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 0.3rem;
    }

    .alert-box {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        color: white;
        padding: 1.2rem 1.8rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1rem;
        margin: 1rem 0;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.82; } }

    .safe-box {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        color: #0a1a0a;
        padding: 1.2rem 1.8rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1rem;
        margin: 1rem 0;
    }

    .section-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 2.5px;
        color: rgba(255,255,255,0.35);
        margin: 2rem 0 0.8rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(255,255,255,0.06);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    if not os.path.exists("processed_history.csv"):
        return None
    df = pd.read_csv("processed_history.csv")
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    return df

@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl"):
        return None
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

df     = load_data()
bundle = load_model()


# ── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ UALRIS")
    st.markdown("**User Activity Log Risk**  \n**Intelligence System**")
    st.markdown("---")
    if bundle:
        st.success(f"Model: **{bundle['model_name']}**")
        st.info(f"Accuracy: **{bundle['accuracy']*100:.1f}%**")
        st.markdown("**Active Features:**")
        for fc in bundle.get("feature_cols", []):
            st.markdown(f"- `{fc}`")
    else:
        st.warning("model.pkl not found.\nRun `python train_model.py`")
    st.markdown("---")
    n_rows   = st.slider("Records to display", 5, 50, 15)
    show_all = st.checkbox("Show all records", value=False)


# ── Header ────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="badge">UALRIS v1.0</div>
    <h1>User Activity Log <span>Risk Intelligence</span> System</h1>
    <p>Real-time browser behavior classification for cybersecurity monitoring • Powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)


# ── Guard ─────────────────────────────────────────────────────────────
if df is None or len(df) == 0:
    st.error("❌ `processed_history.csv` not found or empty.")
    st.code("python extract_history.py\npython preprocess.py\npython train_model.py\nstreamlit run app.py")
    st.stop()


# ── Metrics ───────────────────────────────────────────────────────────
total      = len(df)
suspicious = int(df["prediction"].sum()) if "prediction" in df.columns else 0
normal     = total - suspicious
avg_risk   = df["risk_score"].mean() if "risk_score" in df.columns else 0
top_domain = df["domain"].value_counts().idxmax() if "domain" in df.columns else "N/A"

c1, c2, c3, c4, c5 = st.columns(5)
for col, val, lbl in zip(
    [c1, c2, c3, c4, c5],
    [total, normal, suspicious, f"{avg_risk:.0f}", top_domain],
    ["Total Sessions", "Normal", "Suspicious", "Avg Risk Score", "Top Domain"],
):
    col.markdown(f"""
    <div class="metric-card">
        <div class="val">{val}</div>
        <div class="lbl">{lbl}</div>
    </div>
    """, unsafe_allow_html=True)


# ── Alert Banner ──────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Threat Status</div>", unsafe_allow_html=True)

if "prediction" in df.columns:
    susp_pct = suspicious / total * 100
    if susp_pct > 30:
        st.markdown(f"""
        <div class="alert-box">
            ⚠️ UALRIS ALERT — SUSPICIOUS ACTIVITY DETECTED!
            {suspicious} of {total} sessions flagged ({susp_pct:.1f}%) — Immediate investigation recommended.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="safe-box">
            ✅ UALRIS STATUS: NORMAL — Browsing behavior within acceptable parameters ({susp_pct:.1f}% flagged).
        </div>
        """, unsafe_allow_html=True)


# ── Activity Table ────────────────────────────────────────────────────
st.markdown("<div class='section-title'>User Activity Log</div>", unsafe_allow_html=True)

display_cols = []
for c in ["datetime", "domain", "hour_of_day", "visit_frequency",
          "is_search_activity", "is_burst", "is_night", "risk_score", "label_text"]:
    if c in df.columns:
        display_cols.append(c)
for c in ["title", "url", "page_title", "visited_url"]:
    if c in df.columns and c not in display_cols:
        display_cols = [c] + display_cols

view_df = df if show_all else (
    df.sort_values("datetime", ascending=False).head(n_rows)
    if "datetime" in df.columns else df.head(n_rows)
)

# ── FIX 1: row highlighting only, no background_gradient (no matplotlib needed)
def color_rows(row):
    if "label_text" in row.index and row["label_text"] == "Suspicious":
        return ["background-color: rgba(255,65,108,0.18); color: #ff8fa3"] * len(row)
    return [""] * len(row)

styled = view_df[display_cols].style.apply(color_rows, axis=1)

# ── FIX 2: use width='stretch' instead of use_container_width=True
st.dataframe(styled, width="stretch", height=350)


# ── Charts ────────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Intelligence Analytics</div>", unsafe_allow_html=True)

col_l, col_r = st.columns(2)

with col_l:
    st.markdown("##### 🌐 Domain Visit Frequency")
    if "domain" in df.columns:
        top_n = df["domain"].value_counts().head(15).reset_index()
        top_n.columns = ["domain", "count"]
        fig = px.bar(top_n, x="count", y="domain", orientation="h",
                     color="count", color_continuous_scale="Tealgrn", template="plotly_dark")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          showlegend=False, margin=dict(l=0,r=0,t=10,b=0),
                          yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

with col_r:
    st.markdown("##### 🕐 Activity by Hour of Day")
    if "hour_of_day" in df.columns:
        hourly = df.groupby("hour_of_day").size().reset_index(name="visits")
        fig2 = px.area(hourly, x="hour_of_day", y="visits",
                       template="plotly_dark", color_discrete_sequence=["#00f5a0"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           margin=dict(l=0,r=0,t=10,b=0),
                           xaxis=dict(tickmode="linear", tick0=0, dtick=2))
        fig2.update_traces(fill="tozeroy", line_color="#00f5a0")
        st.plotly_chart(fig2, width="stretch")

col3, col4 = st.columns(2)

with col3:
    st.markdown("##### 🎯 Normal vs Suspicious Sessions")
    if "label_text" in df.columns:
        pie_data = df["label_text"].value_counts().reset_index()
        pie_data.columns = ["label", "count"]
        fig3 = px.pie(pie_data, names="label", values="count", color="label",
                      color_discrete_map={"Normal": "#00f5a0", "Suspicious": "#ff416c"},
                      template="plotly_dark", hole=0.45)
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig3, width="stretch")

with col4:
    st.markdown("##### 📈 Risk Score Distribution")
    if "risk_score" in df.columns:
        fig4 = px.histogram(df, x="risk_score", nbins=30,
                            template="plotly_dark", color_discrete_sequence=["#7b2ff7"])
        fig4.add_vline(x=50, line_dash="dash", line_color="#ff416c",
                       annotation_text="Risk Threshold", annotation_position="top right")
        fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig4, width="stretch")


# ── Risk Timeline ─────────────────────────────────────────────────────
if "datetime" in df.columns and "risk_score" in df.columns:
    st.markdown("<div class='section-title'>Risk Intelligence Timeline</div>", unsafe_allow_html=True)
    timeline_df = df.dropna(subset=["datetime"]).sort_values("datetime").tail(300)
    fig5 = px.scatter(
        timeline_df, x="datetime", y="risk_score",
        color="label_text" if "label_text" in timeline_df.columns else None,
        color_discrete_map={"Normal": "#00f5a0", "Suspicious": "#ff416c"},
        template="plotly_dark", opacity=0.75,
        hover_data=["domain"] if "domain" in timeline_df.columns else None,
    )
    fig5.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,0.3)",
                   annotation_text="Risk Threshold")
    fig5.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       margin=dict(l=0,r=0,t=10,b=0), height=280)
    st.plotly_chart(fig5, width="stretch")


# ── Footer ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:rgba(255,255,255,0.18); font-size:0.72rem;'>"
    "UALRIS — User Activity Log Risk Intelligence System • For authorized security monitoring only"
    "</p>",
    unsafe_allow_html=True,
)