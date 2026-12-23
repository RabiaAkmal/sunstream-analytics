import joblib
import pandas as pd

# STEP 1: Load saved model
model = joblib.load("models/solar_model.pkl")
# Check feature importance

tree = model.named_steps["classifier"]

feature_names = model.named_steps["preprocessor"].get_feature_names_out()

importance = tree.feature_importances_

print("\nFeature Importance:")

for name, value in sorted(
    zip(feature_names, importance),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{name}: {value:.4f}")

print("Saved model loaded successfully!")
# STEP 2: Test different weather conditions

new_data = pd.DataFrame([
    {
        "city": "Islamabad",
        "irradiance_allsky": 500.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 0.0,
        "hour": 12,
        "month": 6
    },
    {
        "city": "Islamabad",
        "irradiance_allsky": 500.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 35.0,
        "humidity_pct": 30.0,
        "wind_speed_ms": 1.0,
        "pressure_kpa": 99.5,
        "rainfall_mm": 0.0,
        "hour": 12,
        "month": 6
    },
    {
        "city": "Islamabad",
        "irradiance_allsky": 500.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 25.0,
        "humidity_pct": 85.0,
        "wind_speed_ms": 5.0,
        "pressure_kpa": 99.5,
        "rainfall_mm": 10.0,
        "hour": 12,
        "month": 6
    }
])

   

# STEP 3: Make prediction
# Display input given to model
predictions = model.predict(new_data)
probabilities = model.predict_proba(new_data)

classes = model.classes_

for i in range(len(new_data)):

    print(f"\nTest Case {i + 1}")
    print("City:", new_data.iloc[i]["city"])
    print("Irradiance:", new_data.iloc[i]["irradiance_allsky"])

    print("Predicted Category:", predictions[i])

    print("Prediction Probabilities:")

    for j, category in enumerate(classes):
        print(f"{category}: {probabilities[i][j] * 100:.2f}%")
# STEP 4: Display result
print("\n--- SOLAR IRRADIANCE PREDICTION ---")

print("City:", new_data["city"].iloc[0])

print("Predicted Next-Hour Irradiance Category:",
      predictions[0])
print("\nCities learned by the model:")

encoder = model.named_steps["preprocessor"].named_transformers_["cat"]

print(encoder.categories_[0])
# STEP 5: Test predictions for all 10 cities

print("\n--- TESTING ALL 10 CITIES ---")

cities = [
    "Lahore",
    "Karachi",
    "Islamabad",
    "Faisalabad",
    "Multan",
    "Peshawar",
    "Quetta",
    "Rawalpindi",
    "Hyderabad",
    "Gwadar"
]

# Use the same weather conditions for every city
city_test_data = pd.DataFrame([
    {
        "city": city,
        "irradiance_allsky": 500.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 0.0,
        "hour": 12,
        "month": 6
    }
    for city in cities
])

# Generate predictions
city_predictions = model.predict(city_test_data)

# Display results
for city, prediction in zip(cities, city_predictions):

    print("\nCity:", city)
    print("Predicted Category:", prediction)

print("\nAll 10 cities tested successfully!")
# STEP 6: Test different irradiance values

print("\n--- IRRADIANCE SENSITIVITY TEST ---")

irradiance_values = [100.0, 300.0, 500.0, 700.0]

irradiance_test_data = pd.DataFrame([
    {
        "city": "Islamabad",
        "irradiance_allsky": value,
        "irradiance_clearsky": 800.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 0.0,
        "hour": 12,
        "month": 6
    }
    for value in irradiance_values
])

irradiance_predictions = model.predict(irradiance_test_data)

for value, prediction in zip(
    irradiance_values,
    irradiance_predictions
):
    print("\nIrradiance:", value)
    print("Predicted Category:", prediction)

print("\nIrradiance sensitivity test completed!")
# STEP 7: Test different weather conditions

print("\n--- WEATHER SENSITIVITY TEST ---")

weather_test_data = pd.DataFrame([
    {
        "city": "Islamabad",
        "irradiance_allsky": 500.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 20.0,
        "humidity_pct": 30.0,
        "wind_speed_ms": 1.0,
        "pressure_kpa": 99.5,
        "rainfall_mm": 0.0,
        "hour": 12,
        "month": 6
    },
    {
        "city": "Islamabad",
        "irradiance_allsky": 500.0,
        "irradiance_clearsky": 800.0,
        "temperature_c": 40.0,
        "humidity_pct": 90.0,
        "wind_speed_ms": 8.0,
        "pressure_kpa": 98.0,
        "rainfall_mm": 10.0,
        "hour": 12,
        "month": 6
    }
])

weather_predictions = model.predict(weather_test_data)
weather_probabilities = model.predict_proba(weather_test_data)

for i in range(len(weather_test_data)):

    print(f"\nWeather Test {i + 1}")
    print("Temperature:", weather_test_data.iloc[i]["temperature_c"])
    print("Humidity:", weather_test_data.iloc[i]["humidity_pct"])
    print("Wind Speed:", weather_test_data.iloc[i]["wind_speed_ms"])
    print("Rainfall:", weather_test_data.iloc[i]["rainfall_mm"])

    print("Predicted Category:", weather_predictions[i])

    print("Prediction Probabilities:")

    for j, category in enumerate(model.classes_):
        print(
            f"{category}: "
            f"{weather_probabilities[i][j] * 100:.2f}%"
        )

print("\nWeather sensitivity test completed!")
# STEP 8: Hour Sensitivity Test

print("\n--- HOUR SENSITIVITY TEST ---")

hours = [6, 9, 12, 15, 18, 21]

hour_test_data = pd.DataFrame([
    {
        "city": "Islamabad",
        "irradiance_allsky": 300.0,
        "irradiance_clearsky": 500.0,
        "temperature_c": 30.0,
        "humidity_pct": 55.0,
        "wind_speed_ms": 2.5,
        "pressure_kpa": 99.5,
        "rainfall_mm": 0.0,
        "hour": hour,
        "month": 6
    }
    for hour in hours
])

hour_predictions = model.predict(hour_test_data)
hour_probabilities = model.predict_proba(hour_test_data)

for i, hour in enumerate(hours):

    print(f"\nHour: {hour}:00")
    print("Predicted Category:", hour_predictions[i])

    for j, category in enumerate(model.classes_):
        print(
            f"{category}: "
            f"{hour_probabilities[i][j] * 100:.2f}%"
        )

print("\nHour sensitivity test completed!")
# STEP 9: Actual vs Predicted Testing

print("\n--- ACTUAL VS PREDICTED TESTING ---")

# Load the unseen testing dataset
test_df = pd.read_csv("data/splits/test.csv")

# Select 10 random records
sample_data = test_df.sample(n=10, random_state=42)

# Separate input features and actual answers
X_sample = sample_data.drop(columns=["target", "timestamp"])
actual_values = sample_data["target"]

# Generate predictions
predicted_values = model.predict(X_sample)

# Compare actual and predicted values
results = pd.DataFrame({
    "City": sample_data["city"].values,
    "Timestamp": sample_data["timestamp"].values,
    "Actual Category": actual_values.values,
    "Predicted Category": predicted_values,
    "Correct": actual_values.values == predicted_values
})

print(results.to_string(index=False))

# Calculate accuracy for these 10 records
sample_accuracy = results["Correct"].mean() * 100

print(f"\nSample Accuracy: {sample_accuracy:.2f}%")
print("\nActual vs Predicted testing completed!")
# STEP 10: Full Test Dataset Evaluation

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("\n--- FULL TEST DATASET EVALUATION ---")

# Load complete testing dataset
test_df = pd.read_csv("data/splits/test.csv")

# Separate features and actual target
X_test = test_df.drop(columns=["target", "timestamp"])
y_test = test_df["target"]

# Predict using the reloaded saved model
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nTotal Test Records:", len(X_test))
print("Correct Predictions:", (y_test == y_pred).sum())
print("Incorrect Predictions:", (y_test != y_pred).sum())

print(f"\nFull Test Accuracy: {accuracy * 100:.2f}%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["Low", "Medium", "High"]
))

print("\nFull test dataset evaluation completed!")