import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
import numpy as np

# STEP 1: Load training dataset
train_df = pd.read_csv("data/splits/train.csv")

# STEP 2: Separate timestamp, input features and target

timestamps = pd.to_datetime(train_df["timestamp"])

X_train = train_df.drop(
    columns=["target", "timestamp"]
)

y_train = train_df["target"]

# STEP 3: Identify numerical columns
numerical_features = [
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

# STEP 4: Identify categorical columns
categorical_features = ["city"]

# STEP 5: Display information
print("Numerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

print("\nTraining Data Shape:", X_train.shape)
print("Target Shape:", y_train.shape)

print("\nData preparation for ML Pipeline completed!")

# STEP 6: Create numerical transformer
numerical_transformer = StandardScaler()

# STEP 7: Create categorical transformer
categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

# STEP 8: Combine transformers
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\nPreprocessing transformers created successfully!")


# STEP 9: Create Machine Learning Pipeline

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ]
)

print("\nMachine Learning Pipeline created successfully!")
# STEP 10: Define hyperparameter search space

param_grid = {
    "classifier__max_depth": [5, 10, 15],
    "classifier__min_samples_split": [2, 10]
}
# STEP 11: Configure chronological cross-validation

# Get all unique timestamps in chronological order
unique_timestamps = np.sort(timestamps.unique())

# Create time-based splits
tscv = TimeSeriesSplit(n_splits=3)

# Store training and validation indices
cv_splits = []

for train_time_idx, valid_time_idx in tscv.split(unique_timestamps):

    train_times = unique_timestamps[train_time_idx]
    valid_times = unique_timestamps[valid_time_idx]

    train_idx = np.flatnonzero(
        timestamps.isin(train_times)
    )

    valid_idx = np.flatnonzero(
        timestamps.isin(valid_times)
    )

    cv_splits.append((train_idx, valid_idx))

print("\nChronological Cross-Validation configured!")
print("Number of folds:", len(cv_splits))
#step12
grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    cv=cv_splits,
    scoring="accuracy",
    n_jobs=1,
    verbose=2
)
# STEP 13: Start Grid Search

print("\nStarting Grid Search...")

grid_search.fit(X_train, y_train)

print("\nGrid Search Completed!")
# STEP 14: Display Best Parameters

print("\nBest Parameters:")
print(grid_search.best_params_)
# STEP 15: Display Best CV Score

print("\nBest Cross-Validation Accuracy:")
print(grid_search.best_score_ * 100, "%")
# STEP 16: Display Total Fits

print("\nTotal Model Fits:")
print(len(grid_search.cv_results_["params"]) * len(cv_splits))

# STEP 10: Held-Out Test Evaluation

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load testing dataset
test_df = pd.read_csv("data/splits/test.csv")

# Separate features and target
X_test = test_df.drop("target", axis=1)
y_test = test_df["target"]

# Get best model
best_model = grid_search.best_estimator_

# Predict on unseen testing data
y_pred = best_model.predict(X_test)

# Calculate accuracy
test_accuracy = accuracy_score(y_test, y_pred)

print("\n--- HELD-OUT TEST EVALUATION ---")

print("Test Accuracy:", test_accuracy * 100, "%")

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

# STEP 11: Save the best trained model

import joblib
import os

# Create models directory
os.makedirs("models", exist_ok=True)

# Save the complete pipeline
joblib.dump(
    best_model,
    "models/solar_model.pkl"
)

print("\nModel saved successfully!")