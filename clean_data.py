"""Step 2: remove missing, duplicate and impossible values."""
import pandas as pd

data = pd.read_csv("weather.csv")
start = len(data)
data = data.dropna().drop_duplicates()
data = data[data["humidity"].between(0, 100)
            & data["pressure"].between(870, 1085)
            & data["temperature"].between(-10, 55)
            & data["wind_speed"].between(0, 200)]
data.to_csv("clean_weather.csv", index=False)
print("Rows removed:", start - len(data))
print("Saved clean_weather.csv:", len(data), "rows")
