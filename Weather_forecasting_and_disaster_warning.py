import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score



np.random.seed(42)

data_size = 1000

data = pd.DataFrame({
    "temperature": np.random.uniform(15, 35, data_size),   
    "humidity": np.random.uniform(40, 100, data_size),    
    "wind_speed": np.random.uniform(0, 20, data_size),     
    "pressure": np.random.uniform(980, 1030, data_size)    
})


data["heavy_rain"] = (
    (data["humidity"] > 80) & (data["pressure"] < 1000)
).astype(int)


X = data.drop("heavy_rain", axis=1)
y = data["heavy_rain"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)


predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")


def disaster_warning(temp, humidity, wind, pressure):
    sample = pd.DataFrame([{
        "temperature": temp,
        "humidity": humidity,
        "wind_speed": wind,
        "pressure": pressure
    }])
    
    prediction = model.predict(sample)[0]
    
    if prediction == 1:
        print("⚠️ WARNING: High chance of heavy rainfall — possible flood risk!")
    else:
        print("✅ Weather looks stable. No immediate disaster risk.")


disaster_warning(24, 90, 10, 995)

       

