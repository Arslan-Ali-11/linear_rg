# 🚗 Car Price Prediction Model — OLX Pakistan

A machine learning project that predicts used car prices in the Pakistani market using listing data scraped from **OLX Pakistan**. The trained model is saved as a ready-to-use pipeline, intended to power a frontend application where users can get an instant price estimate for their car.
# 🖥️ Frontend — Car Price Predictor (Streamlit App)
 A simple, interactive web app built with Streamlit that lets users select their car's details and get an instant price estimate from the trained Linear Regression model.
 ![alt text](image.png)
## 📋 Table of Contents

- [About the Dataset](#about-the-dataset)
- [Preprocessing](#preprocessing) [file](data_process.ipynb)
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
4. **Encode categorical columns** — `company name`, `car model`, `fuel`, `transmission`, `condition`, and `color` are converted into numeric form using **One-Hot Encoding**, since machine learning models can't work with raw text. Unknown categories at prediction time are safely ignored rather than causing errors.
5. **Pass through numeric columns** — `year` and `mileage` are already numeric, so they're left as-is.
6. **Log-transform the target** — `price` is log-transformed before training and exponentiated back after prediction. This corrects for the heavy right-skew in price and prevents the model from ever predicting a negative price.

All of this is wrapped into a single `scikit-learn` **Pipeline**, so raw input data goes in one end and a price prediction comes out the other — no manual preprocessing steps needed at inference time.

## Model Training

- **Algorithm:** Linear Regression (wrapped in a `TransformedTargetRegressor` for the log-transform)
- **Framework:** scikit-learn
- **Pipeline structure:** `ColumnTransformer` (encoding) → `TransformedTargetRegressor(LinearRegression)`
- **Evaluation metrics:** R² score, Mean Absolute Error (MAE), Root Mean Squared Error (RMSE)

Two versions of the model were trained:

1. **Full dataset** — all 647 rows, all brands..

## Results

| Model Version | Rows Used | R² | MAE (PKR) | RMSE (PKR) |
|---|---|---|---|---|
| Full dataset | 647 | 0.56 | 1,115,765 | 2,732,741 |

**Notes on results:**
- An R² of ~0.56 means the model explains roughly half of the variation in price. The rest is likely driven by factors not in the dataset, such as accident history, specific trim level, or negotiation.
- The higher RMSE in the brand-filtered model is caused by a small number of very high-priced outlier listings (e.g. a luxury variant) that the model under-predicts — RMSE penalizes large individual errors much more heavily than MAE does.

## Benefits of This Model

- **Instant price estimation** — buyers and sellers on platforms like OLX can get a fair price reference for a used car in seconds, instead of manually comparing dozens of listings.
- **Reduces mispricing** — helps sellers avoid listing too high (no buyers) or too low (losing money), and helps buyers spot overpriced listings.
