import streamlit as st
import pandas as pd
import joblib

# Load models
rf_model = joblib.load("rf_model.pkl")

# Apply CSS
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚡ Rockfall AI Dashboard")
menu = st.sidebar.radio("Navigation", ["Dashboard", "Predictions", "Alerts", "Upload Data", "Results", "AI Assistant"])

# Dashboard Layout
if menu == "Dashboard":
    st.title(" Rockfall Prediction System")
    
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Current Risk Level")
        st.warning("High ⚠️")

    with col2:
        st.subheader("Active Alerts")
        st.error("0 Active Alerts")

    with col3:
        st.subheader("System Status")
        st.success("Operational ✅")

    st.markdown("### Recent Activity")
    st.info("✔️ New prediction completed – Zone analysis for Sector B (10 mins ago)")
    st.warning("⚠️ Moderate risk detected – Zone 3 (45 mins ago)")
    st.success("✔️ System check completed – All sensors normal (2 hrs ago)")

    st.markdown("### Quick Actions")
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.button("Run Prediction")
    with c2: st.button("View Alerts")
    with c3: st.button("Upload Data")
    with c4: st.button("View Reports")
    # Upload CSV
# -----------------------------
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    # Read uploaded file
    data = pd.read_csv(uploaded_file)
    st.write("📂 Uploaded Data Preview:", data.head())

    # Check required columns
    required_cols = ["rainfall", "slope", "vibration"]
    if all(col in data.columns for col in required_cols):
        # Predict
        X = data[required_cols]
        predictions = rf_model.predict(X)

        # Map labels
        mapping = {0: "✅ Safe", 1: "⚠️ Warning", 2: "🚨 Danger"}
        data["Prediction"] = [mapping[p] for p in predictions]

        st.write("🔮 Predictions:")
        st.dataframe(data)

    else:
        st.error(f"CSV must contain columns: {required_cols}")