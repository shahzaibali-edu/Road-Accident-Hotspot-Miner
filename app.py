import os
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

st.set_page_config(
    page_title="P13 Road-Accident Hotspot Miner",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------
# Theme: professional dashboard styling (no logic changes)
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
      #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
        visibility: hidden;
      }
      [data-testid="stHeader"] { background: transparent; }
      .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
      }
      html, body, [class*="css"] {
        font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
      }
      .hero {
        background: linear-gradient(120deg, #0b2545 0%, #13315c 55%, #8d0801 130%);
        border-radius: 16px;
        padding: 28px 34px 24px 34px;
        color: #ffffff;
        margin-bottom: 18px;
        box-shadow: 0 8px 24px rgba(11, 37, 69, 0.25);
      }
      .hero .eyebrow {
        font-size: 0.78rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #f4d35e;
        font-weight: 700;
        margin-bottom: 6px;
      }
      .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        line-height: 1.15;
        color: #ffffff;
      }
      .hero p {
        margin: 10px 0 0 0;
        font-size: 1.0rem;
        color: #dbe7f5;
        max-width: 900px;
      }
      .kpi-row {
        display: flex;
        gap: 14px;
        flex-wrap: wrap;
        margin: 4px 0 20px 0;
      }
      .kpi {
        flex: 1 1 180px;
        background: #f4f7fb;
        border: 1px solid #d9e4f0;
        border-top: 4px solid #13315c;
        border-radius: 12px;
        padding: 14px 18px;
      }
      .kpi .value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0b2545;
        line-height: 1.1;
      }
      .kpi .label {
        font-size: 0.82rem;
        color: #44566b;
        margin-top: 4px;
      }
      [data-testid="stMetric"] {
        background: #f4f7fb;
        border: 1px solid #d9e4f0;
        border-radius: 12px;
        padding: 12px 16px;
      }
      .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #d9e4f0;
      }
      .stTabs [data-baseweb="tab"] {
        font-size: 1.02rem;
        font-weight: 650;
        padding: 10px 18px;
        border-radius: 10px 10px 0 0;
        background: #eef3f9;
        color: #13315c;
      }
      .stTabs [aria-selected="true"] {
        background: #13315c;
        color: #ffffff;
      }
      h2, h3 { color: #0b2545; }
      [data-testid="stDataFrame"] {
        border: 1px solid #d9e4f0;
        border-radius: 12px;
        overflow: hidden;
      }
      .result-card {
        border-radius: 14px;
        padding: 20px 22px;
        color: #ffffff;
        margin-bottom: 14px;
      }
      .result-card .small {
        font-size: 0.8rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        opacity: 0.85;
        font-weight: 700;
      }
      .result-card .big {
        font-size: 1.45rem;
        font-weight: 800;
        line-height: 1.25;
        margin-top: 4px;
      }
      .footer-note {
        margin-top: 34px;
        padding-top: 14px;
        border-top: 1px solid #d9e4f0;
        font-size: 0.85rem;
        color: #5a6b7f;
        line-height: 1.55;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Paths & Cache-Safe Asset Loaders
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HOTSPOTS_PATH = os.path.join(BASE_DIR, "Data", "hotspots_ca_fl_dbscan.parquet")
MODEL_PATH = os.path.join(BASE_DIR, "Models", "lgbm_severity_bundle.joblib")


@st.cache_data
def _read_hotspots(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_resource
def _read_model_bundle(path: str):
    return joblib.load(path)


def load_hotspots():
    if not os.path.exists(HOTSPOTS_PATH):
        return None
    return _read_hotspots(HOTSPOTS_PATH)


def load_model_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    return _read_model_bundle(MODEL_PATH)


# ---------------------------------------------------------------------
# Helpers for Derived Features & Model Input Alignment
# ---------------------------------------------------------------------
PRESETS = {
    "Los Angeles — I-10 / I-110 (CA)": ("CA", 34.0392, -118.2693),
    "Miami — Golden Glades I-95 (FL)": ("FL", 25.9095, -80.2092),
    "San Francisco Bay Area — I-80 (CA)": ("CA", 37.8339, -122.3017),
    "Orlando — I-4 Corridor (FL)": ("FL", 28.4498, -81.4737),
    "Custom Coordinates": None,
}

DAY_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
]

SEVERITY_LABELS = {
    1: "Severity 1 — Minimal Delay",
    2: "Severity 2 — Moderate Delay (Typical Surface Street)",
    3: "Severity 3 — Significant Impact (Typical Freeway/Interstate)",
    4: "Severity 4 — Severe / Extended Closure",
}

SEVERITY_COLORS = {
    1: "#2a9d8f",
    2: "#e9c46a",
    3: "#f4845f",
    4: "#c1121f",
}


def derive_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Fall"


def derive_time_of_day(hour: int) -> str:
    # Values must match the categories the model was trained on.
    if 6 <= hour <= 9:
        return "Morning_Rush (6-9)"
    if 10 <= hour <= 15:
        return "Midday (10-15)"
    if 16 <= hour <= 19:
        return "Evening_Rush (16-19)"
    if 20 <= hour <= 23:
        return "Late_Evening (20-23)"
    return "Night (0-5)"


def derive_visibility_bin(vis: float) -> str:
    # Values must match the categories the model was trained on.
    if vis < 2.0:
        return "Low (<2 mi)"
    if vis <= 7.0:
        return "Moderate (2-7 mi)"
    return "Clear (7+ mi)"


def build_model_input(pipeline, raw_values: dict) -> pd.DataFrame:
    """Align input DataFrame columns and dtypes to the exact fitted pipeline."""
    expected_cols = list(getattr(pipeline, "feature_names_in_", raw_values.keys()))
    row = {col: raw_values.get(col, 0) for col in expected_cols}

    # Ensure DayOfWeek matches whether it was fitted as int (0-6) or string
    if "DayOfWeek" in row:
        num_cols = set()
        for _, step in getattr(pipeline, "steps", []):
            if hasattr(step, "transformers_"):
                for name, _, cols in step.transformers_:
                    if "num" in name.lower() and isinstance(cols, (list, tuple, np.ndarray)):
                        num_cols.update(cols)
        if "DayOfWeek" in num_cols and isinstance(row["DayOfWeek"], str):
            row["DayOfWeek"] = DAY_NAMES.index(row["DayOfWeek"])

    return pd.DataFrame([row], columns=expected_cols)


# ---------------------------------------------------------------------
# Header & Tabs
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">DS-311 Data Mining · Project 13 · NUST</div>
      <h1>Road-Accident Hotspot Miner</h1>
      <p>Where do serious accidents cluster, which conditions are associated
      with severity, and can severity be predicted before the crash?
      Spatial hotspots, association rules, and a leakage-safe severity
      predictor mined from 7.7M US accident records (2016–2023).</p>
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="value">1,343</div>
        <div class="label">DBSCAN hotspots in CA &amp; FL<br/>(eps = 0.25 km, min_samples = 250)</div></div>
      <div class="kpi"><div class="value">500,000</div>
        <div class="label">Stratified sample mined<br/>(severity distribution preserved)</div></div>
      <div class="kpi"><div class="value">0.4662</div>
        <div class="label">LightGBM macro-F1 (test)<br/>pre-crash features only</div></div>
      <div class="kpi"><div class="value">1.66×</div>
        <div class="label">Top rule lift: Junction + Summer<br/>→ high severity</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "📍 Hotspot Map (DBSCAN)",
    "⚡ Live Severity Predictor",
    "📋 High-Risk Rules (Apriori)",
])


# =====================================================================
# TAB 1: DBSCAN HOTSPOT MAP
# =====================================================================
with tab1:
    st.markdown("### Spatial Blackspot Clusters — California & Florida")
    st.caption(
        "Density-based clustering (DBSCAN, haversine distance, eps = 0.25 km, "
        "min_samples = 250). Each circle is one hotspot cluster; hover for detail. "
        "972 clusters in CA and 371 in FL, covering 52% and 65% of state crashes."
    )
    df_hotspots = load_hotspots()
    if df_hotspots is None:
        st.error(
            "Hotspot data could not be loaded. Please make sure "
            "`hotspots_ca_fl_dbscan.parquet` is inside the `Data/` folder."
        )
    else:
        col_f1, col_f2, col_f3 = st.columns([1.2, 1.5, 1.5])
        with col_f1:
            state_opts = ["All (CA & FL)"] + sorted(df_hotspots["State"].dropna().unique().tolist())
            selected_state = st.selectbox("Filter State", state_opts)
        with col_f2:
            min_crashes = st.slider(
                "Minimum Crashes per Hotspot",
                min_value=0,
                max_value=int(df_hotspots["total_crashes"].quantile(0.95)),
                value=0,
                step=50,
            )
        with col_f3:
            min_high_sev = st.slider(
                "Minimum High-Severity Share (%)",
                min_value=0.0,
                max_value=60.0,
                value=0.0,
                step=5.0,
            )

        filtered = df_hotspots[
            (df_hotspots["total_crashes"] >= min_crashes)
            & (df_hotspots["high_sev_pct"] >= min_high_sev)
        ].copy()
        if selected_state != "All (CA & FL)":
            filtered = filtered[filtered["State"] == selected_state]

        m1, m2, m3 = st.columns(3)
        m1.metric("Matching Hotspots", f"{len(filtered):,}")
        m2.metric("Total Crashes Covered", f"{int(filtered['total_crashes'].sum()):,}")
        m3.metric(
            "Avg High-Severity Share",
            f"{filtered['high_sev_pct'].mean():.1f}%" if len(filtered) else "0.0%",
        )

        if len(filtered) == 0:
            st.warning("No hotspots match those filter thresholds. Lower the sliders to see clusters.")
        else:
            filtered["radius_m"] = np.clip(np.sqrt(filtered["total_crashes"]) * 32, 400, 3800)
            filtered["color_r"] = np.clip((filtered["high_sev_pct"] / 45.0) * 255, 110, 255).astype(int)
            filtered["color_g"] = np.clip(165 - (filtered["high_sev_pct"] / 45.0) * 135, 30, 165).astype(int)
            filtered["high_sev_round"] = filtered["high_sev_pct"].round(1)
            st.caption(
                "🟠 **Orange:** lower High-Severity share (mostly Severity 2) → "
                "🔴 **Red:** 45%+ High-Severity (Severity 3–4) · **Circle size:** total crashes"
            )

            view_lat = float(filtered["centroid_lat"].mean())
            view_lng = float(filtered["centroid_lng"].mean())
            zoom = 5.3 if selected_state != "All (CA & FL)" else 3.6

            layer = pdk.Layer(
                "ScatterplotLayer",
                data=filtered,
                get_position="[centroid_lng, centroid_lat]",
                get_radius="radius_m",
                radius_min_pixels=4,
                radius_max_pixels=35,
                get_fill_color="[255, color_g, 20, 210]",
                pickable=True,
                auto_highlight=True,
            )
            tooltip = {
                "html": (
                    "<b>{State} Hotspot #{db_label}</b><br/>"
                    "Total Crashes: {total_crashes}<br/>"
                    "High-Sev (3-4): {high_sev_round}%<br/>"
                    "Coords: ({centroid_lat}, {centroid_lng})"
                ),
                "style": {"backgroundColor": "#1e1e1e", "color": "white"},
            }
            st.pydeck_chart(
                pdk.Deck(
                    layers=[layer],
                    initial_view_state=pdk.ViewState(
                        latitude=view_lat, longitude=view_lng, zoom=zoom
                    ),
                    tooltip=tooltip,
                ),
                use_container_width=True,
            )

            st.markdown("#### Top 15 Hotspots by Crash Volume")
            top15 = (
                filtered.sort_values("total_crashes", ascending=False)
                .head(15)
                .reset_index(drop=True)
            )
            top15.insert(0, "Rank", range(1, len(top15) + 1))

            rename_map = {
                "Rank": "Rank",
                "State": "State",
                "db_label": "Cluster ID",
                "centroid_lat": "Latitude",
                "centroid_lng": "Longitude",
                "total_crashes": "Total Crashes",
                "high_sev_pct": "High-Sev (%)",
                "pre22_crashes": "Pre-2022",
                "post22_crashes": "2022–23",
            }
            keep_cols = [c for c in rename_map if c in top15.columns]
            top15_display = top15[keep_cols].rename(columns=rename_map)

            st.dataframe(
                top15_display,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Latitude": st.column_config.NumberColumn(format="%.4f"),
                    "Longitude": st.column_config.NumberColumn(format="%.4f"),
                    "Total Crashes": st.column_config.NumberColumn(format="%d"),
                    "High-Sev (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Pre-2022": st.column_config.NumberColumn(format="%d"),
                    "2022–23": st.column_config.NumberColumn(format="%d"),
                },
            )

# =====================================================================
# TAB 2: LIVE PRE-CRASH SEVERITY PREDICTOR
# =====================================================================
with tab2:
    st.markdown("### Pre-Crash Severity Predictor — LightGBM")
    bundle = load_model_bundle()
    if bundle is None:
        st.error(
            "Severity model could not be loaded. Please make sure "
            "`lgbm_severity_bundle.joblib` is inside the `Models/` folder."
        )
    else:
        pipeline = bundle["pipeline"]
        multipliers = np.asarray(bundle["multipliers"], dtype=float)

        st.caption(
            "Predicts **traffic-impact severity (1–4)** using only pre-crash context "
            "(location, time, weather, and road class). Post-crash `Distance(mi)` is "
            "deliberately excluded — including it inflates macro-F1 by +0.0646 through "
            "target leakage (see leakage audit in the notebook)."
        )

        col_loc, col_wx, col_road = st.columns([1.15, 1.15, 0.95])

        # --- Column 1: Location & Time ---
        with col_loc:
            st.markdown("#### 📍 Location & Time")
            preset_name = st.selectbox("Location Preset", list(PRESETS.keys()))
            if PRESETS[preset_name] is not None:
                state, lat, lng = PRESETS[preset_name]
                st.caption(f"Locked to preset → **State:** `{state}` · **Lat:** `{lat:.4f}` · **Lng:** `{lng:.4f}`")
            else:
                state = st.selectbox("State", ["CA", "FL", "TX", "NY", "NC", "SC", "PA", "VA", "OR", "MN"])
                lat = st.number_input("Latitude", value=34.0392, min_value=24.0, max_value=50.0, format="%.4f")
                lng = st.number_input("Longitude", value=-118.2693, min_value=-125.0, max_value=-66.0, format="%.4f")

            hour = st.slider("Hour of Day (0–23)", 0, 23, 17)
            month = st.slider("Month (1–12)", 1, 12, 7)
            day_name = st.selectbox("Day of Week", DAY_NAMES, index=0)

            day_idx = DAY_NAMES.index(day_name)
            is_weekend = int(day_idx >= 5)
            sunrise_sunset = "Day" if 6 <= hour < 19 else "Night"
            season = derive_season(month)
            time_of_day = derive_time_of_day(hour)
            st.caption(
                f"Auto-derived → **{sunrise_sunset}** · "
                f"**{time_of_day.replace('_', ' ')}** · **{season}**"
            )

        # --- Column 2: Weather ---
        with col_wx:
            st.markdown("#### 🌦️ Weather Conditions")
            weather_cat = st.selectbox(
                "Weather Category",
                ["Clear", "Cloudy", "Rain", "Fog/Haze", "Snow/Ice"],
            )

            if weather_cat in ("Rain", "Snow/Ice"):
                precip = st.slider(
                    "Precipitation (in/hr)",
                    min_value=0.01,
                    max_value=1.50,
                    value=0.15,
                    step=0.01,
                )
            else:
                precip = 0.0
                st.caption("Precipitation auto-set to **0.00 in/hr** for dry/fog conditions.")

            default_vis = {"Clear": 10.0, "Cloudy": 10.0, "Rain": 5.0, "Fog/Haze": 1.5, "Snow/Ice": 2.0}[weather_cat]
            visibility = st.slider("Visibility (mi)", 0.2, 10.0, default_vis, step=0.2)
            temp_f = st.slider("Temperature (°F)", 0.0, 115.0, 72.0, step=1.0)
            humidity = st.slider("Humidity (%)", 5, 100, 60)
            wind_mph = st.slider("Wind Speed (mph)", 0.0, 45.0, 7.0, step=1.0)
            pressure = st.slider("Barometric Pressure (inHg)", 28.5, 31.0, 29.95, step=0.05)

        # --- Column 3: Roadway Features ---
        with col_road:
            st.markdown("#### 🛣️ Roadway Context")
            st.caption(
                "Leave unchecked for an **open Interstate/freeway** (higher Severity 3 impact). "
                "Check **Traffic Signal** or **Crossing** for urban surface streets (typically Severity 2)."
            )
            junction = int(st.checkbox("Junction / Interchange", value=False))
            traffic_signal = int(st.checkbox("Traffic Signal", value=False))
            crossing = int(st.checkbox("Crossing (Crosswalk)", value=False))
            stop_sign = int(st.checkbox("Stop Sign", value=False))
            station = int(st.checkbox("Transit Station", value=False))
            railway = int(st.checkbox("Railway Crossing", value=False))
            roundabout = int(st.checkbox("Roundabout", value=False))
            give_way = int(st.checkbox("Give Way / Yield", value=False))

        # --- Build Feature Row & Predict ---
        raw_features = {
            "Start_Lat": float(lat),
            "Start_Lng": float(lng),
            "Temperature(F)": float(temp_f),
            "Wind_Chill(F)": float(temp_f),
            "Humidity(%)": float(humidity),
            "Pressure(in)": float(pressure),
            "Visibility(mi)": float(visibility),
            "Wind_Speed(mph)": float(wind_mph),
            "Precipitation(in)": float(precip),
            "Hour": int(hour),
            "Month": int(month),
            "DayOfWeek": int(day_idx),
            "Is_Weekend": int(is_weekend),
            "State": state,
            "Season": season,
            "Time_of_Day": time_of_day,
            "Weather_Category": weather_cat,
            "Visibility_Bin": derive_visibility_bin(visibility),
            "Sunrise_Sunset": sunrise_sunset,
            "Amenity": 0,
            "Bump": 0,
            "Crossing": crossing,
            "Give_Way": give_way,
            "Junction": junction,
            "No_Exit": 0,
            "Railway": railway,
            "Roundabout": roundabout,
            "Station": station,
            "Stop": stop_sign,
            "Traffic_Calming": 0,
            "Traffic_Signal": traffic_signal,
            "Turning_Loop": 0,
        }

        X_input = build_model_input(pipeline, raw_features)
        probs = pipeline.predict_proba(X_input)[0]
        classes = list(pipeline.classes_)

        adj_scores = probs * multipliers
        adj_probs = adj_scores / adj_scores.sum()
        pred_idx = int(np.argmax(adj_probs))
        pred_class = int(classes[pred_idx])

        raw_high_sev_prob = sum(
            p for c, p in zip(classes, probs) if int(c) in (3, 4)
        ) * 100.0

        st.markdown("### Prediction Result")
        res_l, res_r = st.columns([1.1, 1.9])
        with res_l:
            st.markdown(
                f"""
                <div class="result-card"
                     style="background: linear-gradient(120deg,
                            {SEVERITY_COLORS[pred_class]}, #0b2545 160%);">
                  <div class="small">Predicted severity</div>
                  <div class="big">{SEVERITY_LABELS[pred_class]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric("Raw High-Severity (3–4) Probability", f"{raw_high_sev_prob:.1f}%")
            st.caption(
                "Bars show normalized threshold-adjusted scores (tallest bar = predicted class) "
                "from the 31-feature LightGBM pipeline (stratified macro-F1: 0.4662; "
                "5-fold CV: 0.4585 ± 0.0050)."
            )
        with res_r:
            chart_values = [
                {
                    "Severity": f"Severity {int(c)}",
                    "Score": round(float(p) * 100.0, 2),
                    "Color": SEVERITY_COLORS[int(c)],
                }
                for c, p in zip(classes, adj_probs)
            ]
            st.vega_lite_chart(
                {
                    "data": {"values": chart_values},
                    "mark": {"type": "bar", "cornerRadiusEnd": 6, "size": 52},
                    "encoding": {
                        "x": {
                            "field": "Severity",
                            "type": "nominal",
                            "sort": ["Severity 1", "Severity 2", "Severity 3", "Severity 4"],
                            "axis": {"title": None, "labelAngle": 0},
                        },
                        "y": {
                            "field": "Score",
                            "type": "quantitative",
                            "scale": {"domain": [0, 100]},
                            "axis": {"title": "Adjusted score (%)"},
                        },
                        "color": {"field": "Color", "type": "nominal", "scale": None, "legend": None},
                        "tooltip": [
                            {"field": "Severity", "type": "nominal"},
                            {"field": "Score", "type": "quantitative", "title": "Adjusted score (%)"},
                        ],
                    },
                    "height": 320,
                },
                use_container_width=True,
            )


# =====================================================================
# TAB 3: TEMPORALLY VALIDATED APRIORI RULES
# =====================================================================
with tab3:
    st.markdown("### Top High-Severity Association Rules — Severity 3–4")
    st.caption(
        "Mined strictly on the stratified training split (n = 397,440; high-severity "
        "base rate 19.55%) and cross-checked on the held-out test split and the "
        "temporal 2022–23 split."
    )
    st.info(
        "**How to read lift:** lift = 1.66 means crashes under these conditions are "
        "**1.66× as likely** to be high severity (3–4) as the average crash. "
        "Lift above 1 = elevated risk; the temporal columns show whether each rule "
        "held up in 2022–23 or drifted."
    )

    rules_df = pd.DataFrame([
        {
            "Antecedent Conditions": "Junction + Summer",
            "Train Lift": 1.655,
            "Test Lift": 1.572,
            "Pre-2022 Lift": 1.580,
            "2022–23 Lift": 1.618,
            "Temporal Status": "Stable ✅",
        },
        {
            "Antecedent Conditions": "Summer + Rain",
            "Train Lift": 1.454,
            "Test Lift": 1.342,
            "Pre-2022 Lift": 1.328,
            "2022–23 Lift": 1.928,
            "Temporal Status": "Stable (Strengthened) ✅",
        },
        {
            "Antecedent Conditions": "Junction + Late Evening (20–23h)",
            "Train Lift": 1.414,
            "Test Lift": 1.328,
            "Pre-2022 Lift": 1.358,
            "2022–23 Lift": 1.309,
            "Temporal Status": "Stable ✅",
        },
        {
            "Antecedent Conditions": "Summer + Moderate Visibility (2–7 mi)",
            "Train Lift": 1.412,
            "Test Lift": 1.274,
            "Pre-2022 Lift": 1.240,
            "2022–23 Lift": 2.100,
            "Temporal Status": "Stable (Strengthened) ✅",
        },
        {
            "Antecedent Conditions": "Weekend + Junction",
            "Train Lift": 1.405,
            "Test Lift": 1.385,
            "Pre-2022 Lift": 1.475,
            "2022–23 Lift": 0.992,
            "Temporal Status": "Drifted (Source Shift) ⚠️",
        },
    ])
    st.dataframe(
        rules_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Train Lift": st.column_config.NumberColumn(format="%.3f"),
            "Test Lift": st.column_config.NumberColumn(format="%.3f"),
            "Pre-2022 Lift": st.column_config.NumberColumn(format="%.3f"),
            "2022–23 Lift": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.markdown("#### What this means")
    st.markdown(
        "- **Junctions are the recurring risk factor** — they appear in three of the "
        "five strongest rules.\n"
        "- **Summer conditions amplify severity**, especially combined with rain or "
        "moderate visibility; both rules strengthened in 2022–23.\n"
        "- **Weekend + Junction drifted** to lift ≈ 1.0 in 2022–23, consistent with a "
        "reporting-source shift rather than a real change in road risk — which is "
        "exactly why temporal validation matters."
    )

# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-note">
      <b>Data:</b> US Accidents (2016–2023), Moosavi et al. via Kaggle,
      CC BY-NC-SA 4.0 · 500,000-row stratified sample (random_state = 42).<br/>
      <b>Methods:</b> DBSCAN (haversine) vs. MiniBatch K-Means · Apriori/FP-Growth
      association rules with temporal validation · LightGBM severity classification
      with leakage-safe pipelines and 5-fold CV.<br/>
      <b>Team:</b> Mubashara Anees (Data lead) · Shahzaib Ali (Mining lead) ·
      Abdul Ahad Khan (Product lead) — DS-311 Data Mining, BS-AI 2024F, NUST.<br/>
      Severity is traffic-impact severity (1 = minimal delay, 4 = severe closure).
      Predictions are risk indicators, not safety guarantees.
    </div>
    """,
    unsafe_allow_html=True,
)
