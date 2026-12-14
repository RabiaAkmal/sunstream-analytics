import joblib
import pandas as pd

# STEP 1: Load saved model
model = joblib.load("models/solar_model.pkl")

print("Saved model loaded successfully!")

# STEP 2: Create one new weather observation
new_data = pd.DataFrame([
    {
        "city": "Islamabad",
        "irradiance_allsky": 100.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 3.0,
        "hour": 12,
        "month": 6
    },
    {
        "city": "Islamabad",
        "irradiance_allsky": 300.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 3.0,
        "hour": 12,
        "month": 6
    },
    {
        "city": "Islamabad",
        "irradiance_allsky": 500.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 3.0,
        "hour": 12,
        "month": 6
    },
    {
        "city": "Islamabad",
        "irradiance_allsky": 700.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 3.0,
        "hour": 12,
        "month": 6
    }
])

# STEP 3: Make prediction
# Display input given to model
print("\nInput Weather Data:")
print(new_data.to_string(index=False))

# Make prediction
prediction = model.predict(new_data)

# Display prediction probabilities
probabilities = model.predict_proba(new_data)

print("\nPrediction:", prediction[0])

print("\nPrediction Probabilities:")

for category, probability in zip(
    model.classes_,
    probabilities[0]
):
    print(f"{category}: {probability * 100:.2f}%")

# STEP 4: Display result
print("\n--- SOLAR IRRADIANCE PREDICTION ---")

print("City:", new_data["city"].iloc[0])

print("Predicted Next-Hour Irradiance Category:",
      prediction[0])