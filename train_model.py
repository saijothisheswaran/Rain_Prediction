"""Step 3: train the Random Forest on the first 80% of rows."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("clean_weather.csv")
train = data[:int(len(data) * 0.8)]
X = train.drop(columns="rain_tomorrow")
y = train["rain_tomorrow"]

model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42)
model.fit(X, y)
joblib.dump(model, "rain_model.pkl")
print("Trained on", len(train), "rows. Saved rain_model.pkl")
