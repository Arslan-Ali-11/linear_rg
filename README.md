# 🚗 Car Price Prediction Model — OLX Pakistan

A machine learning project that predicts used car prices in the Pakistani market using listing data scraped from **OLX Pakistan**. The trained model is saved as a ready-to-use pipeline, intended to power a frontend application where users can get an instant price estimate for their car.
# 🖥️ Frontend — Car Price Predictor (Streamlit App)
 A simple, interactive web app built with Streamlit that lets users select their car's details and get an instant price estimate from the trained Linear Regression model.
 ![alt text](image.png)

## 📋 Table of Contents

- [About the Dataset](#about-the-dataset)
- [Preprocessing](#preprocessing)
- [Model Training](#model-training)
- [Results](#results)
- [Benefits of This Model](#benefits-of-this-model)
- [Project Files](#project-files)

## About the Dataset

The dataset was built by scraping vehicle listings from **OLX Pakistan**, then cleaned down to **647 rows** and **11 columns**:

| Column | Description |
|---|---|
| `Car Title` | Raw listing title (text) |
| `price` | Listed price in PKR (target variable) |
| `year` | Manufacturing year |
| `mileage` | Distance driven, in km |
| `fuel` | Fuel type (Petrol, Diesel, Hybrid, etc.) |
| `transmission` | Automatic or Manual |
| `company name` | Car brand (Toyota, Suzuki, Honda, etc.) |
| `car model` | Specific model (Corolla Altis, Civic, etc.) — 142 unique values |
| `condition` | Used or New |
| `color` | Car color |
| `seats` | Number of seats |

The data has no missing values. Prices range from roughly **240,000 PKR to 58,500,000 PKR**, with the distribution heavily skewed toward cheaper cars and a long tail of luxury vehicles.

## Preprocessing

Before training, the data goes through these steps:

1. **Drop `Car Title`** — it's just a text combination of brand, model, and year already captured by other columns, so it adds no new information.
2. **Select features** — the model is trained on: `company name`, `car model`, `year`, `mileage`, `fuel`, `transmission`, `condition`, and `color`.
3. **Train/test split** — 80% of the data is used for training, 20% is held out for testing, using a fixed random seed for reproducibility.
4. **Encode categorical columns** — explained in detail in the section below.
5. **Pass through numeric columns** — `year` and `mileage` are already numeric, so they're left as-is.
6. **Log-transform the target** — `price` is log-transformed before training and exponentiated back after prediction. This corrects for the heavy right-skew in price and prevents the model from ever predicting a negative price.

All of this is wrapped into a single `scikit-learn` **Pipeline**, so raw input data goes in one end and a price prediction comes out the other — no manual preprocessing steps needed at inference time.

---

## 🔢 Categorical Column Encoding

This is one of the most important steps in the entire pipeline, so it deserves a detailed explanation.

### Why encoding is needed

Machine learning models are purely mathematical — they can only work with numbers. But several columns in our dataset contain text:

| Column | Example values |
|---|---|
| `company name` | Toyota, Honda, Suzuki |
| `car model` | Corolla Altis, Civic, Cultus VXL |
| `fuel` | Petrol, Diesel, Hybrid, CNG |
| `transmission` | Automatic, Manual |
| `condition` | Used, New |
| `color` | White, Black, Silver, Grey |

We can't feed the word "Toyota" directly into a Linear Regression equation. We need to convert these words into numbers first — but in a way that doesn't introduce false relationships.

### Why not just use Label Encoding?

A naive approach would be to assign each category a number: Toyota = 1, Honda = 2, Suzuki = 3... But this creates a problem — the model would interpret Toyota (1) as "less than" Honda (2) and "less than" Suzuki (3), implying some order or ranking between the brands that doesn't exist. There is no mathematical relationship between car brands; they are just different categories.

### One-Hot Encoding — the correct approach

Instead of assigning a single number, **One-Hot Encoding** creates a separate binary column (0 or 1) for each unique category. For example, the `company name` column with 31 unique brands becomes 31 new columns:

| company_Toyota | company_Honda | company_Suzuki | company_MG | ... |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | ... |
| 0 | 1 | 0 | 0 | ... |
| 0 | 0 | 1 | 0 | ... |

Each row has exactly one `1` and all other columns as `0`. This way the model sees brands as independent switches — no false ordering or mathematical relationship is implied between them.

### Encoding applied to each categorical column

| Column | Unique values | Columns created after encoding |
|---|---|---|
| `company name` | 31 | 31 |
| `car model` | 142 | 142 |
| `fuel` | 8 | 8 |
| `transmission` | 2 | 2 |
| `condition` | 2 | 2 |
| `color` | 15 | 15 |
| `year` + `mileage` | numeric | 2 (passed through unchanged) |
| **Total** | | **202 columns** |

So our original 8 feature columns expand into 202 columns after encoding — mostly driven by `car model` having 142 unique values.

### Handling unknown categories

We used `handle_unknown='ignore'` in the `OneHotEncoder`:

```python
OneHotEncoder(handle_unknown='ignore')
```

This means if a user enters a brand or model at prediction time that was never seen during training, the encoder simply treats all its dummy columns as 0 — instead of throwing an error and crashing. This makes the model robust in production.

### How it's implemented — ColumnTransformer

Encoding is applied selectively using `ColumnTransformer` — only the text columns go through `OneHotEncoder`, while numeric columns pass through untouched:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

categorical_cols = ['company name', 'car model', 'fuel', 'transmission', 'condition', 'color']
numeric_cols = ['year', 'mileage']

preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ('num', 'passthrough', numeric_cols)
])
```

This `preprocessor` is then included as the first step in the scikit-learn `Pipeline`, so encoding happens automatically every time `.fit()` or `.predict()` is called — no need to manually encode new input data before getting a prediction.

## Model Training

- **Algorithm:** Linear Regression (wrapped in a `TransformedTargetRegressor` for the log-transform)
- **Framework:** scikit-learn
- **Pipeline structure:** `ColumnTransformer` (encoding) → `TransformedTargetRegressor(LinearRegression)`
- **Evaluation metrics:** R² score, Mean Absolute Error (MAE), Root Mean Squared Error (RMSE)

Two versions of the model were trained:

1. **Full dataset** — all 647 rows, all brands.
2. **Top-3 brands only** — filtered to the three best-represented brands (Toyota, Suzuki, Honda — 447 rows combined), to test whether reducing brand variety improves consistency.

## Results

| Model Version | Rows Used | R² | MAE (PKR) | RMSE (PKR) |
|---|---|---|---|---|
| Full dataset | 647 | 0.56 | 1,115,765 | 2,732,741 |
| Top-3 brands (Toyota/Suzuki/Honda) | 447 | 0.58 | 1,076,513 | 4,470,066 |

**Notes on results:**
- An R² of ~0.56–0.58 means the model explains roughly half of the variation in price. The rest is likely driven by factors not in the dataset, such as accident history, specific trim level, or negotiation.
- The higher RMSE in the brand-filtered model is caused by a small number of very high-priced outlier listings (e.g. a luxury variant) that the model under-predicts — RMSE penalizes large individual errors much more heavily than MAE does.

## Benefits of This Model

- **Instant price estimation** — buyers and sellers on platforms like OLX can get a fair price reference for a used car in seconds, instead of manually comparing dozens of listings.
- **Reduces mispricing** — helps sellers avoid listing too high (no buyers) or too low (losing money), and helps buyers spot overpriced listings.
- **Lightweight and fast** — Linear Regression is computationally cheap, so predictions are near-instant, making it suitable for a responsive frontend/web app.
- **Easy frontend integration** — the trained pipeline is saved as a single `.pkl` file (handles encoding, scaling, and inverse log-transform internally), so a backend just needs to load it and call `.predict()` — no need to reimplement preprocessing logic.
- **Dropdown-ready** — valid category options (brands, models, fuel types, colors, etc.) are exported separately as JSON, so frontend dropdown menus always match what the model was actually trained on.
- **Realistic outputs** — the log-transform on price guarantees the model never returns a nonsensical negative price.

## Project Files

| File | Description |
|---|---|
| `cars_data_10_cleaned.csv` | Cleaned dataset (647 rows) |
| `car_price_model.pkl` | Trained pipeline (all brands) |
| `car_price_model_top3brands.pkl` | Trained pipeline (Toyota/Suzuki/Honda only) |
| `dropdown_options.json` | Valid dropdown values for the full-dataset model |
| `dropdown_options_top3brands.json` | Valid dropdown values for the brand-filtered model |

### Example usage

```python
import joblib
import pandas as pd

model = joblib.load('car_price_model.pkl')

new_car = pd.DataFrame([{
    'company name': 'Honda',
    'car model': 'Civic',
    'year': 2018,
    'mileage': 60000,
    'fuel': 'Petrol',
    'transmission': 'Automatic',
    'condition': 'Used',
    'color': 'White'
}])

predicted_price = model.predict(new_car)[0]
print(f'Predicted price: {predicted_price:,.0f} PKR')
```
