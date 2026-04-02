import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Postpartum Mood Prediction", layout="wide")

# ---------- CUSTOM STYLE ----------
st.markdown("""
    <style>
    .main {background-color: #f5f7fb;}
    .title {text-align:center; font-size:42px; font-weight:700; color:#1e3a5f;}
    .subtitle {text-align:center; color:#6b7280; margin-bottom:30px;}
    .card {
        background:white;
        padding:25px;
        border-radius:12px;
        box-shadow:0 4px 12px rgba(0,0,0,0.08);
        margin-bottom:20px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">Postpartum Mood Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered early risk detection for better maternal care</div>', unsafe_allow_html=True)

# ---------- DATA GENERATION ----------
@st.cache_data
def generate_data():
    np.random.seed(42)
    data = pd.DataFrame({
        "age": np.random.randint(18, 45, 300),
        "stress_level": np.random.randint(1, 10, 300),
        "support_system": np.random.randint(1, 5, 300),
        "hormonal_changes": np.random.randint(1, 5, 300),
        "sleep_hours": np.random.uniform(4, 10, 300),
        "physical_activity": np.random.randint(0, 5, 300),
    })

    risk_score = (
        data["stress_level"] * 0.4 +
        (5 - data["support_system"]) * 0.3 +
        (6 - data["sleep_hours"]) * 0.2 +
        data["hormonal_changes"] * 0.2
    )

    data["postpartum_mood"] = (risk_score > 5).astype(int)
    return data

# ---------- MODEL TRAIN ----------
@st.cache_resource
def train_model(data):
    X = data.drop("postpartum_mood", axis=1)
    y = data["postpartum_mood"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    return model

data = generate_data()
model = train_model(data)

# ---------- INPUT FORM ----------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.header("Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.slider("Age", 18, 45, 25)
    stress = st.slider("Stress Level", 1, 10, 5)

with col2:
    support = st.slider("Support System", 1, 5, 3)
    hormones = st.slider("Hormonal Changes", 1, 5, 3)

with col3:
    sleep = st.slider("Sleep Hours", 3.0, 10.0, 7.0)
    activity = st.slider("Physical Activity", 0, 5, 2)

st.markdown('</div>', unsafe_allow_html=True)

# ---------- PREDICTION ----------
if st.button("Predict Risk"):
    input_data = np.array([[age, stress, support, hormones, sleep, activity]])
    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.markdown('<div class="card">', unsafe_allow_html=True)

    if pred == 1:
        st.error("⚠️ High Risk of Postpartum Mood Disorder")
    else:
        st.success("✅ Low Risk")

    st.write(f"**Risk Probability:** {prob:.2%}")
    st.progress(float(prob))

    st.markdown('</div>', unsafe_allow_html=True)