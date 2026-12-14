import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

# STEP 1: Load training data
train_df = pd.read_csv("data/splits/train.csv")

# STEP 2: Separate X and y
X_train = train_df.drop("target", axis=1)
y_train = train_df["target"]

# STEP 3: Create baseline model
baseline = DummyClassifier(strategy="most_frequent")

# STEP 4: Train baseline
baseline.fit(X_train, y_train)

# STEP 5: Calculate baseline accuracy
baseline_predictions = baseline.predict(X_train)

accuracy = accuracy_score(
    y_train,
    baseline_predictions
)

print("Baseline Model Accuracy:", accuracy * 100, "%")