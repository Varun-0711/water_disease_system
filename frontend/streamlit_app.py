"""
streamlit_app.py – Full Dashboard for the GAN-Based Early Warning System.

Tabs:
    1. 💧 Water Quality   — Image upload + manual entry form + trend chart
    2. 🏥 Patient Records — CSV upload + ward bar chart + disease breakdown
    3. 🤖 GAN Simulator   — Run synthetic outbreak simulation + curve plot
    4. ⚠️  Risk Prediction — Risk gauge + probability + recommendations
    5. 🗺️  Alerts & Map    — Folium ward map + alert history

Run with:
    cd d:\\kpr anti\\water_disease_system
    streamlit run frontend/streamlit_app.py
"""

import os
import sys
import json
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import folium
import sqlite3
from streamlit_folium import st_folium

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Backend API base URL ──────────────────────────────────────────────────────
# Use 127.0.0.1 instead of localhost to avoid IPv6 resolution issues on Windows
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Water-Borne Disease Early Warning System – Coimbatore",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Inline CSS for premium look ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }

    .main-header h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        color: #fff !important;
    }

    .main-header p {
        margin: 0.4rem 0 0;
        opacity: 0.85;
        font-size: 1rem;
    }

    .metric-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        text-align: center;
    }

    .metric-card .label {
        font-size: 0.82rem;
        color: #6b7280;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
        margin-top: 0.3rem;
    }

    .risk-high   { color: #dc2626 !important; }
    .risk-medium { color: #d97706 !important; }
    .risk-low    { color: #059669 !important; }

    .alert-box {
        background: #fef2f2;
        border: 1px solid #fca5a5;
        border-left: 5px solid #dc2626;
        border-radius: 8px;
        padding: 1rem 1.5rem;
        margin: 1rem 0;
        color: black;
    }

    .st-emotion-cache-1y4p8pa { max-width: 100% !important; }

    div[data-testid="stForm"] {
        background: #f9fafb;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #e5e7eb;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: API call wrapper
# ─────────────────────────────────────────────────────────────────────────────
def api_get(endpoint: str, **kwargs):
    try:
        r = requests.get(f"{API_BASE}{endpoint}", **kwargs, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.warning(f"⚠️ Backend not reachable: {e}. Start FastAPI with `uvicorn backend.main:app --reload`")
        return None


def api_post(endpoint: str, method: str = "POST", **kwargs):
    try:
        if method == "DELETE":
            r = requests.delete(f"{API_BASE}{endpoint}", **kwargs, timeout=15)
        else:
            r = requests.post(f"{API_BASE}{endpoint}", **kwargs, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.HTTPError as e:
        url = f"{API_BASE}{endpoint}"
        st.error(f"API Error: {r.status_code} at {url} — {r.text}")
        return None
    except Exception as e:
        st.warning(f"⚠️ Backend not reachable: {e}. Start FastAPI with `uvicorn backend.main:app --reload`")
        return None


def direct_clear_db():
    """Fallback: Directly clear SQLite database if API fails."""
    try:
        db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "water.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM patient_records")
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Direct DB Clear Failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>💧 GAN-Based Early Warning System</h1>
    <p>Water-Borne Disease Outbreak Prediction &nbsp;|&nbsp; Coimbatore District, Tamil Nadu</p>
</div>
""", unsafe_allow_html=True)

# Check API status
health = api_get("/health")
if health:
    st.success(f"✅ Backend running — {health.get('system','')}")
else:
    st.error("❌ Backend offline. Run: `uvicorn backend.main:app --reload --port 8000`")

st.divider()


# ─────────────────────────────────────────────────────────────────────────────
#  Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💧 Water Quality",
    "🏥 Patient Records",
    "🤖 GAN Simulator",
    "⚠️ Risk Prediction",
    "🗺️ Alerts & Map",
])


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 1 – Water Quality
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("💧 Water Quality Analysis")
    st.markdown("Enter water parameters manually **or** upload a water sample photo for CNN analysis.")

    col_a, col_b = st.columns([1, 1], gap="large")

    # ── Manual Entry ─────────────────────────────────────────────────────────
    with col_a:
        st.markdown("#### 📝 Manual Parameter Entry")
        ward_opt = st.selectbox("Ward", [
            "RS Puram", "Gandhipuram", "Peelamedu", "Saibaba Colony",
            "Singanallur", "Vadavalli", "Kuniyamuthur", "Podanur",
            "Ukkadam", "Ganapathy", "Other",
        ])
        
        # Real-time synchronization logic
        def sync_input(source_key, target_key):
            st.session_state[target_key] = st.session_state[source_key]

        params = [
            ("pH Level", "ph", 0.0, 14.0, 7.2, 0.1),
            ("Hardness (mg/L)", "hardness", 0.0, 1000.0, 150.0, 1.0),
            ("Solids (mg/L)", "solids", 0.0, 20000.0, 250.0, 10.0),
            ("Chloramines (ppm)", "chlor", 0.0, 20.0, 4.0, 0.1),
            ("Sulfate (mg/L)", "sulfate", 0.0, 1000.0, 250.0, 1.0),
            ("Conductivity (μS/cm)", "cond", 0.0, 2000.0, 400.0, 10.0),
            ("Organic Carbon (ppm)", "carbon", 0.0, 50.0, 10.0, 0.1),
            ("Trihalomethanes (μg/L)", "trihalo", 0.0, 200.0, 50.0, 1.0),
            ("Turbidity (NTU)", "turbidity", 0.0, 50.0, 2.0, 0.1)
        ]

        val_map = {}
        for label, key, min_v, max_v, def_v, step in params:
            # Initialize state if not present
            s_key = f"s_{key}"
            n_key = f"n_{key}"
            if s_key not in st.session_state:
                st.session_state[s_key] = def_v
            if n_key not in st.session_state:
                st.session_state[n_key] = def_v
                
            c1, c2, c3 = st.columns([1.5, 2.5, 1])
            with c1: st.markdown(f"<br><span style='color: white;'><b>{label}</b></span>", unsafe_allow_html=True)
            with c2: 
                # Slider updates the number input
                st.slider(label, min_v, max_v, key=s_key, step=step, on_change=sync_input, args=(s_key, n_key), label_visibility="collapsed")
            with c3: 
                # Number input updates the slider
                st.number_input(label, min_v, max_v, key=n_key, step=step, on_change=sync_input, args=(n_key, s_key), label_visibility="collapsed")
            
            val_map[key] = st.session_state[s_key]
        
        loc_text  = st.text_input("Location description", placeholder="e.g. Borewell near RS Puram market")
        submitted = st.button("🔍 Analyse Water Quality", use_container_width=True)

        if submitted:
            result = api_post("/water/manual", json={
                "ph": val_map["ph"], 
                "hardness": val_map["hardness"],
                "tds": val_map["solids"],
                "chloramines": val_map["chlor"],
                "sulfate": val_map["sulfate"],
                "conductivity": val_map["cond"],
                "organic_carbon": val_map["carbon"],
                "trihalomethanes": val_map["trihalo"],
                "turbidity": val_map["turbidity"],
                "ward": ward_opt, 
                "location": loc_text,
            })
            if result:
                score = result["quality_score"]
                status = result.get("quality_status", "Unknown") # Updated from backend
                potability = result.get("potability")
                prob = result.get("potability_probability")
                
                # Determine color and text for potability display
                pot_color = {"Good": "green", "Average": "orange", "Bad": "red"}.get(status, "gray")
                pot_text = status # Use status (Good/Average/Bad) as the potability label
                
                st.success(f"**Quality Score: {score}/100 — Potability: :{pot_color}[{pot_text}] ({round(prob*100, 1) if prob is not None else 'N/A'}%) based on the quality score**")
                
                # Gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=score,
                    title={"text": "Water Quality Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar":  {"color": "#2563eb"},
                        "steps": [
                            {"range": [0,  40], "color": "#fee2e2"},
                            {"range": [40, 70], "color": "#fef9c3"},
                            {"range": [70, 100],"color": "#dcfce7"},
                        ],
                        "threshold": {"line": {"color": "red", "width": 4}, "value": 40},
                    },
                    number={"suffix": "/100"},
                ))
                fig.update_layout(height=280, margin=dict(t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)

    # ── Image Upload ─────────────────────────────────────────────────────────
    with col_b:
        st.markdown("#### 📷 Upload Water Sample Image")
        st.caption("Accepts JPEG or PNG. CNN will estimate turbidity, colour, and contamination.")

        uploaded_img = st.file_uploader(
            "Upload water sample photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
        )
        img_ward = st.selectbox("Ward (for image)", [
            "RS Puram", "Gandhipuram", "Peelamedu", "Singanallur",
            "Ukkadam", "Saibaba Colony", "Vadavalli", "Other",
        ], key="img_ward")

        if uploaded_img is not None:
            st.image(uploaded_img, caption="Uploaded water sample", use_container_width=True)
            if st.button("🔬 Run CNN Analysis", use_container_width=True):
                with st.spinner("Running CNN analysis..."):
                    files  = {"file": (uploaded_img.name, uploaded_img.getvalue(), uploaded_img.type)}
                    result = api_post(f"/water/image?ward={img_ward}", files=files)
                if result:
                    cnn = result.get("cnn_estimates", {})
                    risk = result.get("risk_level", "Unknown")
                    st.info(f"**Quality Score: {result['quality_score']}/100** — Risk: **{risk}**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Turbidity",     f"{cnn.get('turbidity', 'N/A')} NTU")
                    c2.metric("Color Index",   f"{cnn.get('color_index', 'N/A')}")
                    c3.metric("Contamination", f"{round(cnn.get('contamination_score', 0)*100,1)}%")


# ═════════════════════════════════════════════════════════════════════════════


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 2 – Patient Records
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🏥 Patient Records Ingestion")
    st.markdown(
        "Upload a CSV file with patient records. "
        "The system will auto-detect disease keywords and aggregate by ward."
    )

    # Fetch summary for top metrics
    summary = api_get("/patients/summary") or {"total_records": 0, "ward_summary": {}, "disease_summary": {}, "daily_series": []}
    
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("📊 Total Records", summary.get("total_records", 0))
    with m2:
        st.metric("🏘️ Wards Covered", len(summary.get("ward_summary", {})))
    with m3:
        st.metric("🕒 Latest Reading", summary.get("daily_series", [{}])[-1].get("date", "N/A") if summary.get("daily_series") else "None")
    
    st.divider()

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("#### 📤 Upload Patient CSV")
        st.caption("Required columns: patient_id, age, gender, location, date, symptoms, diagnosis, hospital")

        csv_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

        if csv_file is not None:
            df_preview = pd.read_csv(csv_file)
            st.dataframe(df_preview.head(10), use_container_width=True)
            csv_file.seek(0)

            if st.button("📥 Ingest Records", use_container_width=True):
                with st.spinner("Processing CSV..."):
                    files = {"file": (csv_file.name, csv_file.getvalue(), "text/csv")}
                    result = api_post("/patients/upload", files=files)
                if result:
                    st.success(f"✅ {result.get('records_inserted', 0)} records ingested!")
                    breakdown = result.get("disease_breakdown", {})
                    if breakdown:
                        st.markdown("**Disease Type Breakdown:**")
                        st.json(breakdown)
        
        st.divider()
        st.markdown("#### 🗑️ Data Management")
        if st.button("🗑️ Clear All Patient Records", use_container_width=True):
            # Simple confirmation via session state
            st.session_state["confirm_delete"] = True
        
        if st.session_state.get("confirm_delete"):
            st.warning("⚠️ Are you sure? This will delete all ingested patient data.")
            col_y, col_n = st.columns(2)
            if col_y.button("✅ Yes, Clear All", use_container_width=True, type="primary"):
                res = api_post("/patients/clear")
                if res:
                    st.success("All records cleared.")
                else:
                    st.info("API clearing failed, attempting direct database reset...")
                    if direct_clear_db():
                        st.success("Database cleared directly.")
                st.session_state["confirm_delete"] = False
                st.rerun()
            if col_n.button("❌ Cancel", use_container_width=True):
                st.session_state["confirm_delete"] = False
                st.rerun()

    with col2:
        st.markdown("#### 📊 Ward-Wise Case Summary")
        if summary.get("ward_summary"):
            wd = summary["ward_summary"]
            df_ward = pd.DataFrame(list(wd.items()), columns=["Ward", "Cases"])
            df_ward = df_ward.sort_values("Cases", ascending=True)

            fig = px.bar(
                df_ward, x="Cases", y="Ward", orientation="h",
                title="Cases by Ward",
                color="Cases",
                color_continuous_scale=["#dcfce7", "#fef9c3", "#fee2e2"],
            )
            fig.update_layout(height=380, showlegend=False, coloraxis_showscale=False,
                              plot_bgcolor="#f8fafc", paper_bgcolor="#f8fafc")
            st.plotly_chart(fig, use_container_width=True)

            # Disease pie chart
            ds = summary.get("disease_summary", {})
            if ds:
                df_dis = pd.DataFrame(list(ds.items()), columns=["Disease", "Count"])
                fig2 = px.pie(df_dis, names="Disease", values="Count",
                              title="Disease Distribution",
                              color_discrete_sequence=px.colors.qualitative.Set2)
                fig2.update_layout(height=320)
                st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Upload patient records CSV above to see ward summaries.")

    # Daily trend
    st.markdown("#### 📅 Daily Case Trend")
    if summary.get("daily_series"):
        df_daily = pd.DataFrame(summary["daily_series"])
        fig3 = px.area(
            df_daily, x="date", y="count",
            title="Daily Reported Cases – Coimbatore District",
            color_discrete_sequence=["#2563eb"],
        )
        fig3.update_layout(height=300, plot_bgcolor="#f8fafc", paper_bgcolor="#f8fafc")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        # Preview sample CSV static chart
        csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "data", "patient_records", "sample_patients.csv")
        if os.path.exists(csv_path):
            df_s = pd.read_csv(csv_path)
            daily = df_s.groupby("date").size().reset_index(name="count")
            fig3 = px.area(daily, x="date", y="count",
                           title="Sample Data – Daily Cases",
                           color_discrete_sequence=["#6366f1"])
            fig3.update_layout(height=300, plot_bgcolor="#f8fafc", paper_bgcolor="#f8fafc")
            st.plotly_chart(fig3, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 3 – GAN Simulator
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("🤖 GAN Outbreak Simulator")
    st.markdown(
        "Use the **Conditional GAN** to generate synthetic epidemic curves. "
        "This helps visualise how outbreaks might evolve under different environmental conditions."
    )

    st.info(
        "💡 **How to train the GAN:** Run `python models/train_gan.py --epochs 100` in your terminal. "
        "Until then, the system uses a mathematically-derived SIR-curve as fallback."
    )

    col1, col2 = st.columns([1, 1.5], gap="large")

    with col1:
        st.markdown("#### ⚙️ Simulation Parameters")
        wq_score  = st.slider("Water Quality Score", 0,   100,  55, key="gan_wq")
        rainfall  = st.slider("Rainfall (mm)",       0,   250,  80, key="gan_rain")
        pop_dens  = st.slider("Population Density (persons/km²)", 100, 3000, 900, key="gan_pop")
        prev_cases = st.slider("Previous Case Count", 0,  100,  20, key="gan_cases")
        sim_days  = st.selectbox("Simulation Period", [14, 30, 60], index=1)

        run_sim = st.button("▶️ Run GAN Simulation", use_container_width=True, type="primary")

    with col2:
        st.markdown("#### 📈 Synthetic Outbreak Curve")
        if run_sim:
            with st.spinner("Generating synthetic outbreak curve..."):
                payload = {
                    "water_quality_score": wq_score,
                    "rainfall_mm":         rainfall,
                    "population_density":  pop_dens,
                    "prev_case_count":     prev_cases,
                    "simulation_days":     sim_days,
                }
                result = api_post("/predict/gan-sim", json=payload)

            if result:
                curve_data = result.get("outbreak_curve", [])
                df_curve   = pd.DataFrame(curve_data)

                fig = px.area(
                    df_curve, x="day", y="synthetic_cases",
                    title=f"Synthetic Outbreak Curve ({result.get('simulation_source','')})",
                    labels={"day": "Day", "synthetic_cases": "Estimated Daily Cases"},
                    color_discrete_sequence=["#dc2626"],
                )
                fig.add_vline(
                    x=result.get("peak_day", 1),
                    line_dash="dash", line_color="#7c3aed",
                    annotation_text=f"Peak: Day {result.get('peak_day','?')} ({result.get('peak_cases','?')} cases)",
                )
                fig.update_layout(height=350, plot_bgcolor="#f8fafc", paper_bgcolor="#f8fafc")
                st.plotly_chart(fig, use_container_width=True)

                c1, c2 = st.columns(2)
                c1.metric("Peak Day",   result.get("peak_day", "N/A"))
                c2.metric("Peak Cases", result.get("peak_cases", "N/A"))
        else:
            st.info("Set parameters and click **Run GAN Simulation** to generate a curve.")


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 4 – Risk Prediction
# ═════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("⚠️ Risk Prediction Engine")
    st.markdown(
        "The system uses a **Random Forest / LSTM model** to compute the current "
        "disease outbreak risk based on water quality and patient data."
    )

    st.info(
        "💡 **To train the risk model:** Run `python models/train_risk.py` in your terminal. "
        "Without training, a rule-based heuristic is used."
    )

    col1, col2 = st.columns([1, 1.5], gap="large")

    with col1:
        st.markdown("#### 🎛️ Override Parameters (optional)")
        st.caption("Leave at 0 to use live data from the database.")
        qs_override   = st.number_input("Avg Quality Score (0=auto)", min_value=0, max_value=100, value=0)
        turb_override = st.number_input("Avg Turbidity (0=auto)",     min_value=0.0, value=0.0, step=0.1)
        cases_override= st.number_input("Total Cases (0=auto)",       min_value=0, value=0)
        rainfall_in   = st.slider("Rainfall (mm)", 0, 250, 60)
        pop_in        = st.slider("Population Density", 100, 3000, 800)
        predict_btn   = st.button("🔮 Predict Risk", use_container_width=True, type="primary")

    with col2:
        st.markdown("#### 📊 Risk Assessment")
        if predict_btn:
            payload = {
                "rainfall_mm":        rainfall_in,
                "population_density": pop_in,
            }
            if qs_override > 0:
                payload["avg_quality_score"] = float(qs_override)
            if turb_override > 0:
                payload["avg_turbidity"]     = float(turb_override)
            if cases_override > 0:
                payload["total_cases"]       = cases_override

            with st.spinner("Running risk model..."):
                result = api_post("/predict/risk", json=payload)

            if result:
                prob  = result.get("probability_percent", 0)
                level = result.get("risk_level", "Low")
                color = {"Low": "green", "Medium": "orange", "High": "red"}.get(level, "blue")

                # Gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prob,
                    title={"text": f"Outbreak Risk: <b>{level}</b>", "font": {"size": 18}},
                    delta={"reference": 70, "decreasing": {"color": "green"}, "increasing": {"color": "red"}},
                    gauge={
                        "axis":  {"range": [0, 100], "ticksuffix": "%"},
                        "bar":   {"color": "#dc2626" if level == "High" else "#d97706" if level == "Medium" else "#059669"},
                        "steps": [
                            {"range": [0,  40], "color": "#dcfce7"},
                            {"range": [40, 70], "color": "#fef9c3"},
                            {"range": [70, 100],"color": "#fee2e2"},
                        ],
                        "threshold": {"line": {"color": "#7c3aed", "width": 3}, "value": 70},
                    },
                    number={"suffix": "%"},
                ))
                fig.update_layout(height=320, margin=dict(t=60, b=10))
                st.plotly_chart(fig, use_container_width=True)

                st.markdown(f"**Model:** {result.get('model_source','')}")
                st.markdown(f"**Recommendation:** {result.get('recommendation','')}")

                if result.get("trigger_alert"):
                    st.markdown("""
                    <div class="alert-box">
                        🚨 <strong>Alert Threshold Exceeded!</strong><br>
                        Risk exceeds 70%. Go to the <em>Alerts & Map</em> tab to trigger an official alert.
                    </div>
                    """, unsafe_allow_html=True)

                # Feature breakdown
                with st.expander("📋 Feature Breakdown"):
                    feats = result.get("features_used", {})
                    st.json(feats)
        else:
            st.info("Click **Predict Risk** to run the model.")


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 5 – Alerts & Map
# ═════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🗺️ Alerts & Coimbatore Threat Map")

    # ── Fetch live data ───────────────────────────────────────────────────────
    summary_map = api_get("/patients/summary") or {}
    ward_cases  = summary_map.get("ward_summary", {})

    # ── Ward coordinates (lat/lon) for Coimbatore ─────────────────────────────
    WARD_COORDS = {
        "RS Puram":        {"lat": 11.0060, "lon": 76.9560},
        "Gandhipuram":     {"lat": 11.0180, "lon": 76.9600},
        "Peelamedu":       {"lat": 11.0270, "lon": 77.0270},
        "Saibaba Colony":  {"lat": 11.0140, "lon": 76.9490},
        "Singanallur":     {"lat": 10.9990, "lon": 77.0530},
        "Vadavalli":       {"lat": 10.9990, "lon": 76.9150},
        "Kuniyamuthur":    {"lat": 10.9800, "lon": 76.9400},
        "Podanur":         {"lat": 10.9700, "lon": 77.0100},
        "Ukkadam":         {"lat": 10.9950, "lon": 76.9700},
        "Ganapathy":       {"lat": 11.0460, "lon": 76.9870},
    }

    # Build ward data rows
    ward_rows = []
    for ward, coords in WARD_COORDS.items():
        cases = ward_cases.get(ward, 0)
        if cases > 100:
            risk_label = "High Risk 🔴"
            color      = "#ef4444"
            size       = 32
        elif cases >= 50:
            risk_label = "Medium Risk 🟠"
            color      = "#f59e0b"
            size       = 24
        elif cases > 0:
            risk_label = "Low Risk 🟢"
            color      = "#facc15"
            size       = 16
        else:
            risk_label = "None 🔵"
            color      = "#22c55e"
            size       = 10
        ward_rows.append({
            "ward":       ward,
            "lat":        coords["lat"],
            "lon":        coords["lon"],
            "cases":      cases,
            "risk":       risk_label,
            "color":      color,
            "size":       size,
            "hover_text": f"<b>{ward}</b><br>Cases: {cases}<br>Status: {risk_label}",
        })

    df_wards = pd.DataFrame(ward_rows)

    # ── Plotly Carto Map ──────────────────────────────────────────────────────
    st.markdown("#### 🗺️ Coimbatore District — Threat Level Map")
    st.caption("Circle size and colour indicate outbreak risk per ward. Data from patient records in the database.")

    fig_map = go.Figure()

    # Group by risk level for a clean legend
    for risk_lbl, grp in df_wards.groupby("risk"):
        fig_map.add_trace(go.Scattermapbox(
            lat=grp["lat"],
            lon=grp["lon"],
            mode="markers",
            name=risk_lbl,
            marker=go.scattermapbox.Marker(
                size=grp["size"],
                color=grp["color"],
                opacity=0.85,
            ),
            text=grp["hover_text"],
            hoverinfo="text",
            customdata=grp[["ward", "cases"]].values,
        ))

    # Red pulsing markers for HIGH-risk wards (extra scatter layer)
    high_risk = df_wards[df_wards["cases"] > 100]
    if not high_risk.empty:
        fig_map.add_trace(go.Scattermapbox(
            lat=high_risk["lat"],
            lon=high_risk["lon"],
            mode="markers+text",
            name="⚠️ Alert Zone",
            marker=go.scattermapbox.Marker(
                size=44,
                color="rgba(220,38,38,0.20)",
                opacity=1.0,
            ),
            text=high_risk["ward"],
            textposition="top center",
            textfont=dict(size=11, color="#ef4444"),
            hoverinfo="skip",
            showlegend=False,
        ))

    fig_map.update_layout(
        mapbox=dict(
            style="carto-positron",
            center=dict(lat=11.002, lon=76.968),
            zoom=11.5,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=520,
        legend=dict(
            title="Risk Level",
            orientation="h",
            x=0, y=1.02,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e5e7eb",
            borderwidth=1,
        ),
        paper_bgcolor="#f8fafc",
    )

    st.plotly_chart(fig_map, use_container_width=True)

    # Static legend badges
    st.markdown("""
    <div style='display:flex; gap:20px; margin-top:4px; font-size:0.85rem; color:#374151;'>
        <span>🔴 <b>High</b> — > 100 cases</span>
        <span>🟠 <b>Medium</b> — 50–99 cases</span>
        <span>🟡 <b>Low</b> — 1–49 cases</span>
        <span>🟢 <b>None</b> — 0 cases</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Alert Controls + Folium Map side by side ──────────────────────────────
    col1, col2 = st.columns([1.2, 1], gap="large")

    with col1:
        st.markdown("#### 🗺️ Ward Overlay (Folium)")
        st.caption("Choropleth of wards coloured by case load.")

        m = folium.Map(
            location=[11.000, 76.960],
            zoom_start=12,
            tiles="CartoDB positron",
        )

        geojson_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "dashboard", "coimbatore_wards.geojson"
        )
        if os.path.exists(geojson_path):
            with open(geojson_path, "r") as f:
                gj = json.load(f)

            def ward_style(feature):
                wname = feature["properties"].get("ward", "")
                c     = ward_cases.get(wname, 0)
                fill  = "#ef4444" if c > 100 else "#f59e0b" if c >= 50 else "#facc15" if c > 0 else "#22c55e"
                return {"fillColor": fill, "color": "white", "weight": 1.5, "fillOpacity": 0.55}

            folium.GeoJson(
                gj,
                style_function=ward_style,
                tooltip=folium.GeoJsonTooltip(
                    fields=["ward", "ward_no"],
                    aliases=["Ward:", "Ward No:"],
                    localize=True,
                ),
            ).add_to(m)

            # Red circle markers for high-risk wards
            for _, row in df_wards[df_wards["cases"] >= 50].iterrows():
                folium.CircleMarker(
                    location=[row["lat"], row["lon"]],
                    radius=12 if row["cases"] > 100 else 8,
                    color="#ef4444" if row["cases"] > 100 else "#f59e0b",
                    fill=True,
                    fill_color="#ef4444" if row["cases"] > 100 else "#f59e0b",
                    fill_opacity=0.8,
                    tooltip=f"⚠️ {row['ward']} — {row['cases']} cases",
                ).add_to(m)

        st_folium(m, width=560, height=380)

    with col2:
        st.markdown("#### 🚨 Trigger Alert")
        latest = api_get("/alerts/latest")
        if latest and latest.get("status") == "alert":
            a = latest
            st.markdown(f"""
            <div class="alert-box">
                🚨 <strong>ACTIVE ALERT — {a.get('risk_level','?')} Risk</strong><br>
                Risk: {a.get('risk_score','?')}%<br>
                Wards: {a.get('affected_wards','?')}<br>
                <small>{a.get('timestamp','')}</small>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.success("✅ No active alerts. System monitoring normally.")

        st.markdown("**Manually trigger alert:**")
        alert_risk  = st.slider("Risk Score (%)", 0, 100, 75)
        alert_level = st.selectbox("Risk Level", ["High", "Medium", "Low"])

        if st.button("🚨 Trigger Alert", use_container_width=True, type="primary"):
            payload = {
                "risk_score":     alert_risk / 100,
                "risk_level":     alert_level,
                "affected_wards": [],
            }
            result = api_post("/alerts/check", json=payload)
            if result:
                if result.get("alert_triggered"):
                    st.error(f"🚨 Alert triggered! Wards: {', '.join(result.get('affected_wards', []))}")
                    with st.expander("📋 Recommended Actions"):
                        st.text(result.get("actions", ""))
                else:
                    st.info("Risk below threshold — no alert triggered.")

        st.divider()

        st.markdown("#### 📜 Alert History")
        alerts = api_get("/alerts/history")
        if alerts:
            for a in alerts[:5]:
                color = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}.get(a.get("risk_level",""), "⚪")
                st.markdown(
                    f"{color} **{a.get('risk_level','')}** — {a.get('risk_score',0)}% "
                    f"| {a.get('timestamp','')[:16]}"
                )
        else:
            st.caption("No alerts stored yet.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center; color:#9ca3af; font-size:0.8rem;'>"
    "GAN-Based Water-Borne Disease Early Warning System &nbsp;|&nbsp; "
    "Coimbatore District &nbsp;|&nbsp; For public health research only"
    "</div>",
    unsafe_allow_html=True,
)
