
import sqlite3
import pandas as pd

# Step 1: Connect to Project 1 database
connection = sqlite3.connect("data/solar_forecaster.db")

print("Database connected successfully!")

# Step 2: Load records from SQLite into Pandas
df = pd.read_sql_query(
    "SELECT * FROM hourly_weather",
    connection
)

print("\nData loaded successfully!")

# Step 3: Display first five records
print("\nFirst five records:")
print(df.head())

# Step 4: Display dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Step 5: Display column information
print("\nDataset information:")
df.info()

# Step 6: Close database connection
connection.close()
print("\nAll column names:")
print(df.columns.tolist())

print("\nDataset dimensions:")
print(df.shape)

print("\nFirst 5 records:")
print(df.head().to_string())
# Step 7: Analyze solar irradiance

print("\n--- Solar Irradiance Analysis ---")

print(df["irradiance_allsky"].describe())


# Step 8: Check unique cities

print("\n--- Available Cities ---")

print(df["city"].unique())


# Step 9: Count records per city

print("\n--- Records Per City ---")

print(df["city"].value_counts())


# Step 10: Check irradiance distribution

print("\n--- Irradiance Value Distribution ---")

print(df["irradiance_allsky"].value_counts(bins=5).sort_index())
# STEP 5: Create next-hour target

# Convert timestamp into datetime format
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort records city-wise and time-wise
df = df.sort_values(["city", "timestamp"]).copy()

# Get next-hour irradiance separately for each city
df["next_hour_irradiance"] = (
    df.groupby("city")["irradiance_allsky"].shift(-1)
)

# Remove last record of each city (no next hour available)
df = df.dropna(subset=["next_hour_irradiance"]).copy()

# Create three provisional classes
df["target"] = pd.cut(
    df["next_hour_irradiance"],
    bins=[-float("inf"), 200, 600, float("inf")],
    labels=["Low", "Medium", "High"]
)

# Check class distribution
print("\n--- Target Class Distribution ---")

print(df["target"].value_counts())

print("\n--- Target Class Percentage ---")

print(df["target"].value_counts(normalize=True) * 100)




print("\nDatabase connection closed!")
