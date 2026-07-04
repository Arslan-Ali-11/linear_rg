# 🚗 Pakistani Used Car Price Predictor — OLX Pakistan

An end-to-end machine learning project that predicts used car prices in Pakistan using real listing data scraped from **OLX Pakistan**. The project covers the full ML workflow — data scraping, cleaning, preprocessing, training two different models, comparing them, and connecting both to a live Streamlit frontend.

---

## 📋 Table of Contents

- [About the Dataset](#about-the-dataset)
- [Preprocessing](#preprocessing)
- [Categorical Column Encoding](#-categorical-column-encoding)
- [Is the Data Linear?](#is-the-data-linear)
- [Model 1 — Linear Regression](#model-1--linear-regression)
- [Model 2 — Decision Tree Regressor](#model-2--decision-tree-regressor)
- [Model Comparison](#model-comparison)
- [Frontend — Streamlit App](#frontend--streamlit-app)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)

---

## About the Dataset

Built by scraping vehicle listings from **OLX Pakistan**, cleaned down to **647 rows** and **11 columns**.

| Column | Description |
|---|---|
| `price` | Listed price in PKR — target variable |
| `year` | Manufacturing year |
| `mileage` | Distance driven in km |
| `fuel` | Fuel type (Petrol, Diesel, Hybrid, CNG, etc.) |
| `transmission` | Automatic or Manual |
| `company name` | Car brand — 31 unique brands |
| `car model` | Specific model — 142 unique models |
| `condition` | Used or New |
| `color` | Car color — 15 unique colors |

No missing values. Prices range from **240,000 to 58,500,000 PKR**, heavily skewed toward cheaper cars with a long tail of luxury listings.

---

## Preprocessing

1. **Drop `Car Title`** — just a text combination of other columns, adds no new information
2. **Select 8 features** — `company name`, `car model`, `year`, `mileage`, `fuel`, `transmission`, `condition`, `color`
3. **Train/test split** — 80% training, 20% test, `random_state=42` for reproducibility
4. **Encode categorical columns** — One-Hot Encoding (see section below)
5. **Pass through numeric columns** — `year` and `mileage` left as-is
6. **Log-transform price** (Linear Regression only) — corrects for heavy right-skew in price and prevents negative predictions

All steps are wrapped in a single scikit-learn **Pipeline** — no manual preprocessing needed at prediction time.

---

## 🔢 Categorical Column Encoding

Machine learning models only understand numbers, but several columns contain text. We use **One-Hot Encoding** to convert them.

### Why not Label Encoding?

Assigning Toyota=1, Honda=2, Suzuki=3 would imply a false ranking — the model would treat Suzuki as mathematically "greater than" Toyota, which makes no sense. Brands are just different categories with no order between them.

### How One-Hot Encoding works

Each unique category gets its own binary (0/1) column:

| company_Toyota | company_Honda | company_Suzuki |
|---|---|---|
| 1 | 0 | 0 |
| 0 | 1 | 0 |
| 0 | 0 | 1 |

Every row has exactly one `1` and the rest `0`. No false ordering, no false mathematical relationship.

### Encoding summary

| Column | Unique values | Columns after encoding |
|---|---|---|
| `company name` | 31 | 31 |
| `car model` | 142 | 142 |
| `fuel` | 8 | 8 |
| `transmission` | 2 | 2 |
| `condition` | 2 | 2 |
| `color` | 15 | 15 |
| `year` + `mileage` | numeric | 2 (unchanged) |
| **Total** | | **202 columns** |

`handle_unknown='ignore'` ensures unseen categories at prediction time do not crash the model.

> ⚠️ **Important:** the order in which columns are listed inside `ColumnTransformer` affects a Decision Tree's split decisions when two splits tie on score. Keep `car model` early in the categorical column list for consistent results.

---

## Is the Data Linear?

Before picking a model, the numeric features (`mileage`, `year`) were plotted against `price` to check whether a straight line actually fits the data.

![Scatter plot comparison](assets\scatter_all_features.png)

The data clearly follows **step-like, non-linear patterns** rather than a straight diagonal — prices jump sharply for very low mileage and very recent years instead of changing at a constant rate. This is exactly why a Decision Tree — which naturally forms step-shaped predictions — was tried as a second model alongside Linear Regression.

---

## Model 1 — Linear Regression

```python
from sklearn.linear_model import LinearRegression
from sklearn.compose import TransformedTargetRegressor

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', TransformedTargetRegressor(
        regressor=LinearRegression(),
        func=np.log,
        inverse_func=np.exp
    ))
])
```

- `TransformedTargetRegressor` applies `log()` to price before training and `exp()` after predicting — prevents negative price predictions.
- Assumes a **straight-line relationship** between features and price.
- Saved as `linear_regression_model.pkl`

---

## Model 2 — Decision Tree Regressor

```python
from sklearn.tree import DecisionTreeRegressor

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', DecisionTreeRegressor(max_depth=6, random_state=42))
])
```

- No log-transform needed — a tree always predicts the average of real prices inside a group, so negative predictions are impossible.
- Asks a series of YES/NO questions to split data into groups, then predicts the average price per group.
- Handles the **non-linear relationships** seen in the scatter plots above much better than a straight line.
- Saved as `decision_tree_model.pkl`

---

## Model Comparison

| Metric | Linear Regression | Decision Tree |
|---|---|---|
| **R²** | 0.56 | **0.61** ✅ |
| **MAE (PKR)** | **1,115,765** ✅ | 1,391,232 |
| **RMSE (PKR)** | 2,732,741 | **2,571,608** ✅ |
| Negative predictions | Possible (without log-transform) | Never |

Scores for both models are also saved to `model_scores.json` so the frontend can display them live.

![Model R2 scores comparison](![alt text](assets\image.png))

---

## Frontend — Streamlit App

`frontend.py` loads **both** trained models (`linear_regression_model.pkl` and `decision_tree_model.pkl`) and runs the same user input through both — showing each model's predicted price side by side, along with their R² scores, so users can compare which model to trust more.

Key features:
- **Cascading dropdowns** — select a brand, and only that brand's models appear. Select a model, and only that model's valid fuel types, colors, transmission, year range, and mileage range appear — all pulled directly from real OLX listings via `car_options_hierarchy.json`.
- **Side-by-side prediction** — both models run on the same input, and both predicted prices are shown together for direct comparison.

![Predicted price screenshot](![alt text](assets\image2.png))

### To run locally

```bash
pip install streamlit pandas scikit-learn joblib
streamlit run frontend.py
```

---

## Project Structure

```
├── models/
│   ├── data_process.ipynb          # Data cleaning notebook
│   ├── decession_regression.ipynb  # Decision Tree training notebook
│   ├── lr_rg.ipynb                 # Linear Regression training notebook
│   ├── decision_tree_model.pkl     # Saved Decision Tree pipeline
│   └── linear_regression_model.pkl # Saved Linear Regression pipeline
├── assets/
│   ├── cars_data_10_cleaned.csv    # Cleaned dataset (647 rows)
│   ├── scatter_plot_comparison.png # Linear vs non-linear data visualization
│   ├── model_r2_scores.png         # Both models' R2 scores (frontend screenshot)
│   └── predicted_price.png         # Predicted price output (frontend screenshot)
├── frontend.py                     # Streamlit app — connects both models
├── car_options_hierarchy.json      # Nested dropdown options for frontend
├── model_scores.json               # R2 / MAE / RMSE for both models
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## How to Run

**Predict a car price from Python, using both models:**

```python
import joblib, pandas as pd

linear_model = joblib.load('models/linear_regression_model.pkl')
tree_model = joblib.load('models/decision_tree_model.pkl')

new_car = pd.DataFrame([{
    'company name': 'Toyota',
    'car model':    'Yaris',
    'year':         2022,
    'mileage':      35000,
    'fuel':         'Petrol',
    'transmission': 'Automatic',
    'condition':    'Used',
    'color':        'White'
}])

print(f'Linear Regression: {linear_model.predict(new_car)[0]:,.0f} PKR')
print(f'Decision Tree:      {tree_model.predict(new_car)[0]:,.0f} PKR')
```

**Run the Streamlit frontend:**

```bash
streamlit run frontend.py
```