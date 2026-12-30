"""Step 4: test the model on the last 20% of rows."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)

data = pd.read_csv("clean_weather.csv")
test = data[int(len(data) * 0.8):]
X = test.drop(columns="rain_tomorrow")
y = test["rain_tomorrow"]

model = joblib.load("rain_model.pkl")
pred = model.predict(X)
print(classification_report(y, pred))

cm = confusion_matrix(y, pred, labels=["No", "Yes"])
ConfusionMatrixDisplay(cm, display_labels=["No rain", "Rain"]).plot(cmap="Blues")
plt.title("Rain prediction test results")
plt.savefig("confusion_matrix.png")
print("Saved confusion_matrix.png")
