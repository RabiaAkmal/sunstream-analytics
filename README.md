# ☀️ Sunsight Analytics: Solar Irradiance Prediction

An end-to-end scikit-learn pipeline that predicts whether **next-hour** solar irradiance in 10 Pakistani cities will be **Low**, **Medium** or **High**. It builds on our Project 1 (ETL and EDA) and includes a Streamlit dashboard with a live prediction form.

## 🎯 The Problem

Given the current weather and sunlight in a city, which category will sunlight fall into one hour from now?

| Category | Next-hour irradiance |
|---|---|
| Low | up to 200 W/m² |
| Medium | above 200, up to 600 W/m² |
| High | above 600 W/m² |

## 📊 Data

- **Source:** NASA POWER Hourly API, collected in Project 1
- **Period:** 2020 to 2024, in Pakistan Standard Time
- **Cities:** Karachi, Lahore, Islamabad, Faisalabad, Multan, Peshawar, Quetta, Rawalpindi, Hyderabad, Gwadar
- **Size:** 438,470 hourly examples
- **Inputs:** city, all-sky irradiance, clear-sky irradiance, temperature, humidity, wind speed, pressure, rainfall, hour, month

## ⚙️ How It Works

1. **Prepare (`prepare_data.py`):** creates the next-hour target and splits the data by time. For each city, the first 80% is for training and the last 20% is the held-out test set.
2. **Preprocess:** `StandardScaler` for numerical columns and `OneHotEncoder` for the city, combined in a `ColumnTransformer`.
3. **Model:** a `DecisionTreeClassifier`, joined with the preprocessing in a single scikit-learn `Pipeline`.
4. **Search:** `GridSearchCV` tests 6 hyperparameter combinations on 3 time-ordered folds (18 fits).
5. **Evaluate:** the best model is tested once on the held-out test set, then saved to `models/solar_model.pkl`.

We split by time instead of randomly, so the model is always tested on data that comes after its training data.

## 📈 Results

Best parameters: `max_depth=10`, `min_samples_split=10`

| Method | Test accuracy | Macro F1 |
|---|---|---|
| Baseline: always the most common class | 64.52% | 0.26 |
| Baseline: next hour same as current hour | 85.27% | 0.79 |
| **Decision Tree pipeline** | **97.22%** | **0.96** |

Cross-validation accuracy was 97.17%, very close to the test accuracy.

Confusion matrix on the 87,700 test records:

| Actual ↓ / Predicted → | Low | Medium | High |
|---|---|---|---|
| **Low** | 55,975 | 611 | 2 |
| **Medium** | 477 | 16,596 | 682 |
| **High** | 0 | 666 | 12,691 |

Almost all mistakes are between neighbouring categories.

### Limitations

- Night hours are always Low, which makes part of the task easy. This is why we also report macro F1.
- The model predicts a category, not an exact value, and only one hour ahead.
- It was trained on 10 cities only.

## 🚀 How to Run

1. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Prepare the data:
   ```
   python prepare_data.py
   ```
3. Train and evaluate the model:
   ```
   python train_model.py
   ```
4. Compare with the baselines:
   ```
   python baseline.py
   ```
5. Launch the dashboard:
   ```
   streamlit run app.py
   ```

## 📁 Main Files

| File | Purpose |
|---|---|
| `extract.py`, `transform.py`, `load.py`, `pipeline.py` | Project 1 ETL code that builds the database |
| `config.py` | Cities, variables and file paths |
| `load_data.py`, `check_database.py` | Explore the database |
| `prepare_data.py` | Creates the target and the train/test split |
| `baseline.py` | Baseline models |
| `train_model.py` | Pipeline, hyperparameter search and evaluation |
| `predict.py` | Tests the saved model on different conditions |
| `app.py` | Streamlit dashboard with the prediction tab |

Built by **The Dev Girlies**. Data: NASA POWER Hourly API.