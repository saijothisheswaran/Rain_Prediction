import json
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI Rain Predictor", page_icon="🌧️", layout="centered")
st.markdown("""<style>
.stApp{background:#f4f8ee;color:#1f3320}
h1,h2,h3,p,label{color:#1f3320!important}
.hero{background:linear-gradient(120deg,#1b5e20,#66bb6a);border-radius:22px;padding:28px;text-align:center}
.hero h1,.hero p{color:#fff!important;margin:0}
.stButton button{width:100%;border-radius:12px;background:#2e7d32;border:0;padding:.8rem}
.stButton button p{color:#fff!important;font-weight:700}
.card{border-radius:22px;padding:24px;text-align:center;margin:12px 0;border:2px solid}
.big{font-size:3.5rem;font-weight:800}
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

st.markdown('<div class="hero"><h1>🌾 Smart Farm Rain Advisor</h1>'
            '<p>Should you water your field today?</p></div>', unsafe_allow_html=True)
st.caption("Random Forest model trained on 1,000 made-up sample records.")

city = st.text_input("📍 Your town", "Chennai")
try:
    place, week = weather(city)
except Exception:
    place, week = None, None
    st.warning("Could not load live weather. Check the name, or set the values yourself.")

if place is not None:
    st.caption(f"📌 {place.get('name', city)}, {place.get('admin1', '')} {place.get('country', '')}")
    st.map(pd.DataFrame({"lat": [place["latitude"]], "lon": [place["longitude"]]}),
           zoom=10, size=300, color="#d32f2f", height=300)

if week is not None and st.session_state.get("city") != city:
    st.session_state.city = city
    st.session_state.update({c: float(week[c].iloc[0]) for c in COLS})
for col, start in zip(COLS, [74.0, 1013.0, 28.0, 14.0]):
    st.session_state.setdefault(col, start)

a, b = st.columns(2)
a.slider("💧 Humidity (%)", 0.0, 100.0, key="humidity")
b.slider("🧭 Pressure (hPa)", 950.0, 1050.0, key="pressure")
a.slider("🌡️ Temperature (°C)", -10.0, 55.0, key="temperature")
b.slider("💨 Wind speed (km/h)", 0.0, 100.0, key="wind_speed")

if st.button("🌱 Check my field"):
    chance = rain_chance(pd.DataFrame([{c: st.session_state[c] for c in COLS}]))[0]
    if chance >= 50:
        icon, text, color, back = "🌧️", "Rain likely. Do not water the field.", "#1565c0", "#e3f2fd"
    else:
        icon, text, color, back = "☀️", "Rain unlikely. Water if the soil is dry.", "#ef6c00", "#fff3e0"
    st.markdown(f'<div class="card" style="border-color:{color};background:{back}">'
                f'<div class="big">{icon} {chance:.0f}%</div><b>{text}</b></div>',
                unsafe_allow_html=True)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    st.session_state.setdefault("history", []).append({
        "Time": now.strftime("%d-%m %H:%M:%S"), "Town": city,
        "Humidity": st.session_state.humidity, "Pressure": st.session_state.pressure,
        "Temp": st.session_state.temperature, "Wind": st.session_state.wind_speed,
        "Rain chance": f"{chance:.0f}%", "Advice": text})

st.subheader("🕘 Prediction history")
history = st.session_state.get("history", [])
if history:
    table = pd.DataFrame(history[::-1])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("⬇️ Download history", table.to_csv(index=False), "history.csv", "text/csv")
    if st.button("🗑️ Clear history"):
        st.session_state.history = []
        st.rerun()
else:
    st.caption("No predictions yet.")

days, compare = st.tabs(["📅 7 days", "⚖️ Compare"])
with days:
    if week is None:
        st.info("Live weather is needed here.")
    else:
        st.subheader("Rain chance for the day after each date (%)")
        st.area_chart(pd.Series(rain_chance(week), index=week.index), color="#2e7d32")
with compare:
    names = st.text_input("Towns (comma separated)", "Chennai, Coimbatore, Madurai")
    result = {}
    for name in [n.strip() for n in names.split(",") if n.strip()][:5]:
        try:
            result[name] = rain_chance(weather(name)[1].head(1))[0]
        except Exception:
            st.warning(f"No data for {name}")
    if result:
        st.subheader("Rain chance for tomorrow (%)")
        st.bar_chart(pd.Series(result), color="#2e7d32")
