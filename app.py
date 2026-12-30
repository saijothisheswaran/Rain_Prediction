import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


@st.cache_resource
def load_model():
    # Made-up sample data for demo
    r = np.random.default_rng(42)
    n = 1000
    X = pd.DataFrame({
        "humidity": r.uniform(30, 100, n),
        "pressure": r.uniform(995, 1025, n),
        "temperature": r.uniform(20, 40, n),
        "wind_speed": r.uniform(0, 30, n),
    })
    score = (0.11*(X.humidity-70) - 0.22*(X.pressure-1008)
             - 0.12*(X.temperature-30) + 0.05*(X.wind_speed-12))
    y = np.where(r.random(n) < 1/(1+np.exp(-score)), "Yes", "No")

    # Train on 800 rows, test on 200
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42)
    model.fit(X[:800], y[:800])
    return model


model = load_model()

st.title("Tomorrow's Rain Prediction")
st.caption("Demo model trained on made-up sample data.")

humidity = st.slider("Humidity (%)", 30, 100, 70)
pressure = st.slider("Pressure (hPa)", 995, 1025, 1008)
temperature = st.slider("Temperature (°C)", 20, 40, 30)
wind_speed = st.slider("Wind speed (km/h)", 0, 30, 10)

if st.button("Predict"):
    row = pd.DataFrame([[humidity, pressure, temperature, wind_speed]],
                       columns=model.feature_names_in_)
    chance = model.predict_proba(row)[0][list(model.classes_).index("Yes")]
    advice = "Skip irrigation" if chance >= 0.5 else "Irrigate if the soil is dry"
    st.success(f"Chance of rain: {chance:.0%}. {advice}.")
    message = ("Rain is likely tomorrow. Do not water the field."
               if chance >= 0.5 else
               "Rain is unlikely tomorrow. Water the field if the soil is dry.")
    st.info(message)

st.subheader("What matters most to the model")
st.bar_chart(pd.Series(model.feature_importances_, index=model.feature_names_in_))
