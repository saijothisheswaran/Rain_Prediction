"""Step 1: create made-up sample weather data."""
import numpy as np
import pandas as pd

r = np.random.default_rng(42)
n = 1000
data = pd.DataFrame({
    "humidity": r.uniform(30, 100, n),
    "pressure": r.uniform(995, 1025, n),
    "temperature": r.uniform(20, 40, n),
    "wind_speed": r.uniform(0, 30, n),
})
score = (0.11*(data.humidity-70) - 0.22*(data.pressure-1008)
         - 0.12*(data.temperature-30) + 0.05*(data.wind_speed-12))
data["rain_tomorrow"] = np.where(r.random(n) < 1/(1+np.exp(-score)), "Yes", "No")
data.to_csv("weather.csv", index=False)
print("Saved weather.csv:", len(data), "rows")
