import streamlit as st
import joblib
import numpy as np
from datetime import datetime

# -------------------------
# Load Models
# -------------------------
zone1_model = joblib.load("PowerConsumption_Zone1_best_model.pkl")
zone2_model = joblib.load("PowerConsumption_Zone2_best_model.pkl")
zone3_model = joblib.load("PowerConsumption_Zone3_best_model.pkl")

# -------------------------
# App Title
# -------------------------
st.title("Tetouan City Power Consumption Predictor ⚡")
st.write("Predict electricity consumption for Zones 1, 2, and 3 based on weather and time features.")

# -------------------------
# User Inputs
# -------------------------
st.sidebar.header("Input Parameters")

# Date & Time
date_input = st.sidebar.date_input("Select Date", datetime.now().date())
time_input = st.sidebar.time_input("Select Time", datetime.now().time())
hour = time_input.hour
day = date_input.day
month = date_input.month
weekday = date_input.weekday()

# Weather conditions
temperature = st.sidebar.number_input("Temperature (°C)", value=25.0)
humidity = st.sidebar.number_input("Humidity (%)", value=60.0)
wind_speed = st.sidebar.number_input("Wind Speed", value=5.0)
gdf = st.sidebar.number_input("General Diffuse Flows", value=200.0)
df = st.sidebar.number_input("Diffuse Flows", value=150.0)

# -------------------------
# Make Predictions
# -------------------------
if st.sidebar.button("Predict Power Consumption"):
    features = np.array([[temperature, humidity, wind_speed, gdf, df,
                          hour, day, month, weekday]])
    
    zone1_pred = zone1_model.predict(features)[0]
    zone2_pred = zone2_model.predict(features)[0]
    zone3_pred = zone3_model.predict(features)[0]
    
    st.subheader("Predicted Power Consumption (kWh)")
    st.write(f"**Zone 1:** {zone1_pred:.2f}")
    st.write(f"**Zone 2:** {zone2_pred:.2f}")
    st.write(f"**Zone 3:** {zone3_pred:.2f}")
