
import sqlite3
import pandas as pd

from sklearn.model_selection import train_test_split
import os


# STEP 1: Connect to database
connection = sqlite3.connect("data/solar_forecaster.db")

# STEP 2: Load data
df = pd.read_sql_query(
    "SELECT * FROM hourly_weather",
    connection
)

connection.close()

# STEP 3: Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# STEP 4: Sort data
df = df.sort_values(["city", "timestamp"]).copy()

# STEP 5: Create next-hour timestamp and irradiance

df["next_timestamp"] = (
    df.groupby("city")["timestamp"].shift(-1)
)

df["next_hour_irradiance"] = (
    df.groupby("city")["irradiance_allsky"].shift(-1)
)


# STEP 6: Verify that the next record is exactly one hour ahead

df["time_difference"] = (
    df["next_timestamp"] - df["timestamp"]
)

df = df[
    df["time_difference"] == pd.Timedelta(hours=1)
].copy()

# Remove temporary columns

df = df.drop(
    columns=["next_timestamp", "time_difference"]
)
# STEP 7: Create target
df["target"] = pd.cut(
    df["next_hour_irradiance"],
    bins=[-float("inf"), 200, 600, float("inf")],
    labels=["Low", "Medium", "High"]
)

# STEP 8: Extract time features
df["hour"] = df["timestamp"].dt.hour
df["month"] = df["timestamp"].dt.month

# STEP 9: Separate input features (X)
X = df[
    [
        "city",
        "irradiance_allsky",
        "irradiance_clearsky",
        "temperature_c",
        "humidity_pct",
        "wind_speed_ms",
        "pressure_kpa",
        "rainfall_mm",
        "hour",
        "month"
    ]
]

# STEP 10: Separate target (y)
y = df["target"]

# STEP 11: Display results
print("\nX Dataset:")
print(X.head())

print("\nY Dataset:")
print(y.head())

print("\nX Shape:", X.shape)
print("Y Shape:", y.shape)

print("\nTarget Distribution:")
print(y.value_counts())

print("\nData preparation completed!")
# STEP 12: Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 13: Display dataset sizes

print("\n--- Training and Testing Shapes ---")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# STEP 14: Check class balance

print("\nTraining Class Distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting Class Distribution:")
print(y_test.value_counts(normalize=True) * 100)

# STEP 15: Create folder for split datasets

os.makedirs("data/splits", exist_ok=True)

# STEP 16: Save training and testing datasets

train_data = X_train.copy()
train_data["target"] = y_train

test_data = X_test.copy()
test_data["target"] = y_test

train_data.to_csv(
    "data/splits/train.csv",
    index=False
)

test_data.to_csv(
    "data/splits/test.csv",
    index=False
)

print("\nTraining and testing datasets saved successfully!")


