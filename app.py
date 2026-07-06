"""
ER Wait Time Prediction — Live Demo Dashboard
Run with:  streamlit run app.py   (from inside the dashboard/ folder)
"""
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="ER Wait Time Predictor", page_icon="🏥", layout="centered")

bundle = joblib.load("model_bundle.pkl")
model = bundle["model"]
FEATURES = bundle["features"]
metrics = bundle["metrics"]
importance_df = bundle["importance"]
median_wait = bundle["median_wait"]

MONTHS = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
          "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
DAYS = {"Sunday": 1, "Monday": 2, "Tuesday": 3, "Wednesday": 4,
        "Thursday": 5, "Friday": 6, "Saturday": 7}
TRIAGE = {"Immediate": 1, "Emergent": 2, "Urgent": 3, "Semi-urgent": 4}
SEX = {"Male": 1, "Female": 2}
RACE = {"White": 1, "Black / African American": 2, "Native American": 3,
         "Asian": 4, "Native Hawaiian / Pacific Islander": 5,
         "More than one race": 6, "Unknown": 9}
PAYMENT = {"Medicare": 11, "Medicaid": 13, "Private insurance": 22,
           "Self-pay": 23, "No charge": 33, "Other": 34}
ARRIVAL_MODE = {"Ambulance": 1, "Walk-in / other transport": 2, "Unknown": 9}
REGION = {"Northeast": 1, "Midwest": 2}

st.title("🏥 ER Wait Time Predictor")
st.caption("Emergency Room Waiting Time Prediction — Capstone Project Demo")

st.divider()
st.subheader("Patient Intake")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", min_value=0, max_value=95, value=45)
    sex = st.selectbox("Sex", list(SEX.keys()))
    month = st.selectbox("Visit Month", list(MONTHS.keys()), index=6)
    day = st.selectbox("Day of Week", list(DAYS.keys()), index=2)
    arrival_hour = st.slider("Arrival Hour (24h)", 0, 23, 14)
    region = st.selectbox("Region", list(REGION.keys()))

with col2:
    triage = st.selectbox("Triage Category", list(TRIAGE.keys()), index=2)
    arrival_mode = st.selectbox("Arrival Mode", list(ARRIVAL_MODE.keys()))
    race = st.selectbox("Race / Ethnicity", list(RACE.keys()))
    payment = st.selectbox("Payment Type", list(PAYMENT.keys()))
    injury = st.radio("Injury-related visit?", ["No", "Yes"], horizontal=True)
    chronic = st.number_input("Total Chronic Conditions", min_value=0, max_value=15, value=1)

# Derived flags
is_weekend = 1 if day in ("Saturday", "Sunday") else 0
is_night = 1 if (arrival_hour >= 22 or arrival_hour <= 5) else 0
is_peak = 1 if (10 <= arrival_hour <= 19) else 0
is_ambulance = 1 if arrival_mode == "Ambulance" else 0

if st.button("Predict Wait Time", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "Visit Month (Num)": MONTHS[month],
        "Day of Week (Num)": DAYS[day],
        "Arrival Hour (0-23)": arrival_hour,
        "Is Weekend (0/1)": is_weekend,
        "Is Night (0/1)": is_night,
        "Is Peak Hour (0/1)": is_peak,
        "Is Ambulance (0/1)": is_ambulance,
        "Age (Years)": age,
        "Sex Code": SEX[sex],
        "Race/Ethnicity Code": RACE[race],
        "Payment Type Code": PAYMENT[payment],
        "Immediacy Code": TRIAGE[triage],
        "Arrival Mode Code": ARRIVAL_MODE[arrival_mode],
        "Region Code": REGION[region],
        "Injury Visit (0/1)": 1 if injury == "Yes" else 0,
        "Total Chronic Conditions": chronic,
    }])[FEATURES]

    pred = model.predict(row)[0]
    pred = max(0, pred)

    st.divider()
    st.subheader("Prediction")
    c1, c2 = st.columns(2)
    c1.metric("Predicted Wait Time", f"{pred:.0f} min")
    c2.metric("Dataset Median Wait", f"{median_wait:.0f} min")

    # --- Rule-based recommendation engine ---
    st.subheader("Staff Recommendation")
    recs = []
    if triage in ("Urgent", "Semi-urgent") and pred > 60:
        recs.append("⚠️ Long wait predicted for a non-critical triage level — flag patient for an early nurse re-check.")
    if is_peak and pred > median_wait * 1.5:
        recs.append("📈 Wait time is climbing during a peak-hour window — consider pulling in extra triage staff for this shift.")
    if age >= 65 and chronic >= 2 and pred > 45:
        recs.append("🩺 Older patient with multiple chronic conditions facing a long wait — prioritize a comfort/status check.")
    if not recs:
        recs.append("✅ Wait time is within a normal range for this patient profile — standard monitoring is sufficient.")
    for r in recs:
        st.write(r)

    st.divider()
    st.subheader("Why this prediction? (Explainability)")
    st.caption("Permutation importance from the trained model — same question SHAP answers: how much worse do predictions get if we scramble one feature?")
    top_features = importance_df.head(6).set_index("feature")
    st.bar_chart(top_features["importance"])

st.divider()
with st.expander("Model performance (test set)"):
    st.write(f"**Ridge baseline** — MAE: {metrics['ridge_mae']:.1f} min, R²: {metrics['ridge_r2']:.3f}")
    st.write(f"**Tuned HistGradientBoosting** — MAE: {metrics['hgb_mae']:.1f} min, R²: {metrics['hgb_r2']:.3f}")
