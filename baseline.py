import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

# STEP 1: Load training and testing data
train_df = pd.read_csv("data/splits/train.csv")
test_df = pd.read_csv("data/splits/test.csv")

# STEP 2: Separate X and y
X_train = train_df.drop(columns=["target", "timestamp"])
y_train = train_df["target"]
X_test = test_df.drop(columns=["target", "timestamp"])
y_test = test_df["target"]

# STEP 3: Baseline 1 - always predict the most common class
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)

# STEP 4: Baseline 2 - assume the next hour stays in the current category
same_pred = pd.cut(
    X_test["irradiance_allsky"],
    bins=[-float("inf"), 200, 600, float("inf")],
    labels=["Low", "Medium", "High"]
).astype(str)

# STEP 5: Compare both baselines on the held-out test set
for name, pred in [("Most common class", dummy_pred), ("Same as current hour", same_pred)]:
    print(f"\n{name}")
    print(f"Test Accuracy: {accuracy_score(y_test, pred) * 100:.2f}%")
    print(f"Macro F1:      {f1_score(y_test, pred, average='macro'):.2f}")