import json
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI Rain Predictor", page_icon="🌧️", layout="wide")
st.markdown("""<style>
.stApp{background:radial-gradient(circle at 85% 0%,#1c3b66,#0b1222 45%);color:#eef3ff}
[data-testid="stSidebar"]{background:#0d1730}
h1,h2,h3,p,label{color:#eef3ff!important}
.stButton button{width:100%;border-radius:40px;background:#8fd3ff;border:0;padding:.8rem}
.stButton button p{color:#0b1222!important;font-weight:700}
.ring{width:230px;height:230px;border-radius:50%;margin:20px auto;display:grid;place-items:center}
.hole{width:190px;height:190px;border-radius:50%;background:#0d1730;display:flex;
flex-direction:column;align-items:center;justify-content:center;font-size:2.6rem;font-weight:700}
.hole small{font-size:.9rem;color:#9db0d0}
</style>""", unsafe_allow_html=True)

COLS = ["humidity", "pressure", "temperature", "wind_speed"]


@st.cache_resource
def load_model():
    r = np.random.default_rng(42)          # made-up sample data for demo
    n = 1000
    X = pd.DataFrame({"humidity": r.uniform(30, 100, n), "pressure": r.uniform(995, 1025, n),
                      "temperature": r.uniform(20, 40, n), "wind_speed": r.uniform(0, 30, n)})
    score = (0.11*(X.humidity-70) - 0.22*(X.pressure-1008)
             - 0.12*(X.temperature-30) + 0.05*(X.wind_speed-12))
    y = np.where(r.random(n) < 1/(1+np.exp(-score)), "Yes", "No")
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                  random_state=42).fit(X[:800], y[:800])


def rain_chance(rows):
    return model.predict_proba(rows[COLS])[:, list(model.classes_).index("Yes")] * 100


def get_json(url, **params):
    with urlopen(url + "?" + urlencode(params), timeout=10) as res:
        return json.load(res)


@st.cache_data(ttl=1800)
def weather(city):
    """3 pm readings for the next 7 days (Open-Meteo)."""
    place = get_json("https://geocoding-api.open-meteo.com/v1/search", name=city, count=1)["results"][0]
    h = get_json("https://api.open-meteo.com/v1/forecast", latitude=place["latitude"],
                 longitude=place["longitude"], timezone="auto", forecast_days=7,
                 hourly="relative_humidity_2m,pressure_msl,temperature_2m,wind_speed_10m")["hourly"]
    df = pd.DataFrame({"time": h["time"], "humidity": h["relative_humidity_2m"],
                       "pressure": h["pressure_msl"], "temperature": h["temperature_2m"],
                       "wind_speed": h["wind_speed_10m"]})
    df = df[df.time.str.endswith("15:00")].dropna()
    df["date"] = df.time.str[:10]
    return place, df.set_index("date")


model = load_model()

with st.sidebar:
    st.header("🌧️ AI Weather")
    st.write("**Algorithm:** Random Forest")
    st.write("**Features:** 4")
    st.write("**Dataset:** 1,000 sample records (made-up)")
    st.caption("AI-Based Rain Prediction System")

st.title("Will it rain tomorrow?")
st.write("Enter a city to load today's 3 pm readings.")
left, right = st.columns([3, 2], gap="large")

with left:
    city = st.text_input("📍 City", "Chennai")
    try:
        place, week = weather(city)
    except Exception:
        place, week = None, None
        st.warning("Could not load live weather. Check the city name, or set the sliders yourself.")

    # fill the sliders once each time a new city loads
    if week is not None and st.session_state.get("city") != city:
        st.session_state.city = city
        st.session_state.update({c: float(week[c].iloc[0]) for c in COLS})
    for col, start in zip(COLS, [74.0, 1013.0, 28.0, 14.0]):
        st.session_state.setdefault(col, start)

    with st.container(border=True):
        st.slider("💧 Humidity (%)", 0.0, 100.0, key="humidity")
        st.slider("🧭 Pressure (hPa)", 950.0, 1050.0, key="pressure")
        st.slider("🌡️ Temperature (°C)", -10.0, 55.0, key="temperature")
        st.slider("💨 Wind speed (km/h)", 0.0, 100.0, key="wind_speed")
        clicked = st.button("Analyze weather")

with right:
    with st.container(border=True):
        chance, title, text = None, "Ready when you are", "Adjust the sliders, then analyze the weather."
        if clicked:
            chance = rain_chance(pd.DataFrame([{c: st.session_state[c] for c in COLS}]))[0]
            title = "Rain likely 🌧️" if chance >= 50 else "Rain unlikely ☀️"
            text = ("Do not water the field." if chance >= 50
                    else "Water the field if the soil is dry.")
        value = "–" if chance is None else f"{chance:.0f}%"
        st.markdown(f"""<div class="ring" style="background:conic-gradient(#8fd3ff {chance or 0}%,#2a3550 0)">
<div class="hole">{value}<small>chance of rain</small></div></div>""", unsafe_allow_html=True)
        st.subheader(title)
        st.write(text)

view = st.radio("View", ["📈 7 days", "🗺️ City map", "⚖️ Compare cities"],
                horizontal=True, label_visibility="collapsed")

if view == "⚖️ Compare cities":
    names = st.text_input("Cities (comma separated)", "Chennai, Coimbatore, Madurai")
    result = {}
    for name in [n.strip() for n in names.split(",") if n.strip()][:5]:
        try:
            result[name] = rain_chance(weather(name)[1].head(1))[0]
        except Exception:
            st.warning(f"No data for {name}")
    if result:
        st.subheader("Rain chance for tomorrow (%)")
        st.bar_chart(pd.Series(result))
elif week is None:
    st.info("Live weather is needed for this view.")
elif view == "📈 7 days":
    st.subheader("Rain chance for the day after each date (%)")
    st.bar_chart(pd.Series(rain_chance(week), index=week.index))
    st.subheader("3 pm temperature (°C) and humidity (%)")
    st.line_chart(week[["temperature", "humidity"]])
else:
    st.map(pd.DataFrame({"lat": [place["latitude"]], "lon": [place["longitude"]]}), zoom=9)
