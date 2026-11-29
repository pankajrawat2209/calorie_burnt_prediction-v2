from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.preprocessing import FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "finalized_model.pkl"
DATA_PATH = BASE_DIR / "data" / "calories.csv"

st.set_page_config(
    page_title="CalorieBurn AI | Workout Expenditure Predictor",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "session_logs" not in st.session_state:
    st.session_state.session_logs = []

st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            padding: 1.8rem 2rem;
            border-radius: 14px;
            border: 1px solid #334155;
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 0.3rem;
        }
        .hero-subtitle {
            font-size: 1rem;
            color: #94a3b8;
            margin: 0;
        }
        .result-card {
            background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
            padding: 1.6rem;
            border-radius: 14px;
            color: white;
            text-align: center;
            box-shadow: 0 8px 20px rgba(234, 88, 12, 0.25);
        }
        .result-value {
            font-size: 3rem;
            font-weight: 800;
            line-height: 1.1;
            margin: 0.3rem 0;
        }
        .result-label {
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            opacity: 0.9;
        }
        .delta-card {
            background: #111827;
            border: 1px solid #374151;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            color: #f9fafb;
            margin-top: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset_summary():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    return {
        "rows": len(df),
        "avg_calories": float(df["Calories"].mean()) if "Calories" in df.columns else None,
        "max_duration": float(df["Duration"].max()) if "Duration" in df.columns else 120.0,
    }


def predict_single(
    model_obj,
    gender: str,
    age: int,
    height: float,
    weight: float,
    duration: float,
    heart_rate: float,
    body_temp: float,
) -> float:
    row = pd.DataFrame(
        [
            {
                "Gender": gender,
                "Age": age,
                "Height": height,
                "Weight": weight,
                "Duration": duration,
                "Heart_Rate": heart_rate,
                "Body_Temp": body_temp,
            }
        ]
    )[FEATURE_COLUMNS]
    return float(model_obj.predict(row)[0])


model = load_model()
dataset_summary = load_dataset_summary()

# Top Hero Banner
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🔥 CalorieBurn AI</div>
        <p class="hero-subtitle">
            Real-time workout calorie expenditure estimator powered by Random Forest Regression.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    st.error(
        "Trained model not found at `models/finalized_model.pkl`. "
        "Run `python train_model.py` first to generate the model."
    )
    st.stop()

# Sidebar: Presets & Daily Target
st.sidebar.header("⚡ Quick Workout Presets")
preset = st.sidebar.radio(
    "Load sample profile:",
    ["Custom Input", "Light Walk (15 min)", "Moderate Jog (30 min)", "HIIT Session (45 min)"],
)

presets = {
    "Custom Input": {"gender": "male", "age": 25, "height": 175.0, "weight": 72.0, "duration": 25.0, "hr": 110.0, "temp": 40.2},
    "Light Walk (15 min)": {"gender": "female", "age": 30, "height": 165.0, "weight": 60.0, "duration": 15.0, "hr": 92.0, "temp": 39.5},
    "Moderate Jog (30 min)": {"gender": "male", "age": 28, "height": 178.0, "weight": 75.0, "duration": 30.0, "hr": 122.0, "temp": 40.8},
    "HIIT Session (45 min)": {"gender": "male", "age": 24, "height": 180.0, "weight": 78.0, "duration": 45.0, "hr": 148.0, "temp": 41.2},
}
selected = presets[preset]

st.sidebar.divider()
st.sidebar.header("🎯 Session Calorie Goal")
calorie_goal = st.sidebar.slider(
    "Target Calories (kcal)",
    min_value=50.0,
    max_value=1200.0,
    value=300.0,
    step=25.0,
)

if st.session_state.session_logs:
    logged_total = sum(item["Calories_kcal"] for item in st.session_state.session_logs)
    st.sidebar.metric("Logged Session Total", f"{logged_total:.1f} kcal")
    if st.sidebar.button("Clear Session Log", use_container_width=True):
        st.session_state.session_logs = []
        st.rerun()

# Navigation Tabs
tab_predict, tab_insights, tab_about = st.tabs(
    ["🧮 Calorie Calculator", "📊 Intensity Simulation", "ℹ️ How It Works"]
)

with tab_predict:
    col_inputs, col_output = st.columns([1.3, 1], gap="large")

    with col_inputs:
        st.subheader("1. Body & Biometric Profile")
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox(
                "Gender",
                options=["male", "female"],
                index=0 if selected["gender"] == "male" else 1,
            )
            height = st.number_input(
                "Height (cm)", min_value=120.0, max_value=230.0, value=selected["height"], step=0.5
            )
        with c2:
            age = st.number_input(
                "Age (years)", min_value=10, max_value=100, value=selected["age"], step=1
            )
            weight = st.number_input(
                "Weight (kg)", min_value=30.0, max_value=200.0, value=selected["weight"], step=0.5
            )

        st.subheader("2. Workout Session Metrics")
        duration = st.slider(
            "Workout Duration (minutes)", min_value=1.0, max_value=120.0, value=selected["duration"], step=1.0
        )
        heart_rate = st.slider(
            "Average Heart Rate (bpm)", min_value=60.0, max_value=200.0, value=selected["hr"], step=1.0
        )
        body_temp = st.slider(
            "Body Temperature (°C)", min_value=36.0, max_value=42.5, value=selected["temp"], step=0.1
        )

    predicted_calories = predict_single(model, gender, age, height, weight, duration, heart_rate, body_temp)
    cal_per_min = predicted_calories / max(duration, 1.0)
    bmi = weight / ((height / 100.0) ** 2)
    goal_progress = min(predicted_calories / max(calorie_goal, 1.0), 1.0)

    # Estimated duration needed to reach target calorie goal at current burn rate
    est_mins_for_goal = calorie_goal / max(cal_per_min, 0.1)

    with col_output:
        st.subheader("Estimated Expenditure")
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Total Calories Burnt</div>
                <div class="result-value">{predicted_calories:.1f} kcal</div>
                <div>Burn Rate: <strong>{cal_per_min:.2f} kcal / min</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.progress(goal_progress, text=f"Goal Progress: {predicted_calories:.1f} / {calorie_goal:.0f} kcal")
        st.caption(f"At {cal_per_min:.2f} kcal/min, ~{est_mins_for_goal:.0f} min reaches your {calorie_goal:.0f} kcal goal.")

        m1, m2, m3 = st.columns(3)
        m1.metric("BMI", f"{bmi:.1f}")
        m2.metric("Duration", f"{int(duration)} min")
        m3.metric("Heart Rate", f"{int(heart_rate)} bpm")

        if heart_rate < 100:
            zone = "Light / Warm-up Zone"
        elif heart_rate < 130:
            zone = "Fat Burn / Aerobic Zone"
        else:
            zone = "High-Intensity Cardio Zone"
        st.info(f"**Session Intensity:** {zone}")

        if st.button("➕ Log Workout to Session", use_container_width=True):
            st.session_state.session_logs.append(
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Preset": preset,
                    "Duration_min": int(duration),
                    "HR_bpm": int(heart_rate),
                    "Calories_kcal": round(predicted_calories, 1),
                    "Rate_kcal_min": round(cal_per_min, 2),
                }
            )
            st.success("Added workout to session log!")

    if st.session_state.session_logs:
        st.divider()
        st.subheader("Session Workout Log")
        st.dataframe(pd.DataFrame(st.session_state.session_logs), use_container_width=True, hide_index=True)

with tab_insights:
    st.subheader("Dynamic Duration & Heart-Rate Sensitivity")
    st.caption("Compare how extending duration or raising average heart rate shifts your predicted burn.")

    sim_hr = st.slider(
        "Simulated Heart Rate (bpm) for Curve",
        min_value=70.0,
        max_value=190.0,
        value=float(heart_rate),
        step=5.0,
    )
    max_sim_duration = st.slider(
        "Max Duration Axis (minutes)",
        min_value=15,
        max_value=120,
        value=60,
        step=15,
    )

    durations = np.linspace(5, max_sim_duration, 16)
    current_curve_df = pd.DataFrame(
        {
            "Gender": [gender] * len(durations),
            "Age": [age] * len(durations),
            "Height": [height] * len(durations),
            "Weight": [weight] * len(durations),
            "Duration": durations,
            "Heart_Rate": [heart_rate] * len(durations),
            "Body_Temp": [body_temp] * len(durations),
        }
    )[FEATURE_COLUMNS]

    sim_curve_df = current_curve_df.copy()
    sim_curve_df["Heart_Rate"] = sim_hr

    chart_df = pd.DataFrame(
        {
            f"Current HR ({int(heart_rate)} bpm)": model.predict(current_curve_df),
            f"Simulated HR ({int(sim_hr)} bpm)": model.predict(sim_curve_df),
        },
        index=np.round(durations, 1),
    )
    chart_df.index.name = "Duration (min)"
    st.line_chart(chart_df, use_container_width=True)

    alt_cal = predict_single(model, gender, age, height, weight, duration, sim_hr, body_temp)
    diff_cal = alt_cal - predicted_calories
    st.markdown(
        f"""
        <div class="delta-card">
            <strong>At {int(duration)} min:</strong> Switching heart rate from <strong>{int(heart_rate)} bpm</strong>
            to <strong>{int(sim_hr)} bpm</strong> changes predicted burn by
            <strong>{diff_cal:+.1f} kcal</strong> (total: <strong>{alt_cal:.1f} kcal</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_about:
    st.subheader("Model & Pipeline Architecture")
    st.markdown(
        """
        - **Algorithm:** Random Forest Regressor (`150` estimators) wrapped in a Scikit-Learn `Pipeline`.
        - **Features Used:** Gender, Age, Height, Weight, Workout Duration, Heart Rate, and Body Temperature.
        - **Preprocessing:** `OneHotEncoder` for categorical gender encoding and passthrough numerical scaling via `ColumnTransformer`.
        - **Dataset:** Trained on recorded exercise sessions in `data/calories.csv`.
        """
    )

    if dataset_summary:
        k1, k2 = st.columns(2)
        k1.metric("Dataset Rows", f"{dataset_summary['rows']:,}")
        if dataset_summary["avg_calories"] is not None:
            k2.metric("Average Dataset Burn", f"{dataset_summary['avg_calories']:.1f} kcal")
            
st.markdown(
    """
    <hr style="margin-top: 3rem; margin-bottom: 1rem; border: none; border-top: 1px solid rgba(128, 128, 128, 0.25);" />
    <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.85rem; color: #6c757d; padding-bottom: 1rem;">
        <div>
            <a href="https://github.com/pankajrawat2209" target="_blank" style="color: #6c757d; text-decoration: none; font-weight: 500;">
                GitHub: @pankajrawat2209
            </a>
            &nbsp;•&nbsp;
            <a href="https://github.com/pankajrawat2209/calorie_burnt_prediction-v2" target="_blank" style="color: #6c757d; text-decoration: none;">
                Source Code
            </a>
        </div>
        <div>
            Designed &amp; Built by <strong>Pankaj Rawat</strong>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)