import streamlit as st
import pandas as pd
import joblib
import json

# ----------------------------------------------------------
# Page setup
# ----------------------------------------------------------
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

st.title("🚗 Pakistani Used Car Price Predictor")
st.write("Compare price predictions from two different models: **Linear Regression** and **Decision Tree**.")

# ----------------------------------------------------------
# Load BOTH trained models + the saved evaluation scores
# (cached so they only load once, not on every interaction)
# ----------------------------------------------------------
@st.cache_resource
def load_models():
    linear_model = joblib.load("linear_regression_model.pkl")
    tree_model = joblib.load("decision_tree_model.pkl")
    return linear_model, tree_model

@st.cache_data
def load_scores():
    with open("model_scores.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_hierarchy():
    with open("car_options_hierarchy.json", "r") as f:
        return json.load(f)

linear_model, tree_model = load_models()
scores = load_scores()
hierarchy = load_hierarchy()

# ----------------------------------------------------------
# Show both models' evaluation scores at the top, so users
# know how trustworthy each model is before predicting
# ----------------------------------------------------------
st.subheader("📊 Model Performance (on test data)")
col1, col2 = st.columns(2)

with col1:
    st.metric("Linear Regression R²", scores["Linear Regression"]["r2"])
    st.caption(f"MAE: {scores['Linear Regression']['mae']:,.0f} PKR")

with col2:
    st.metric("Decision Tree R²", scores["Decision Tree"]["r2"])
    st.caption(f"MAE: {scores['Decision Tree']['mae']:,.0f} PKR")

st.divider()

# ----------------------------------------------------------
# Cascading dropdowns: Company -> Car Model -> characteristics
# ----------------------------------------------------------
company_name = st.selectbox("Company Name", sorted(hierarchy.keys()))
available_models = sorted(hierarchy[company_name].keys())
car_model = st.selectbox("Car Model", available_models)
car_info = hierarchy[company_name][car_model]

with st.form("car_form"):
    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input(
            "Year", min_value=car_info["year_min"], max_value=car_info["year_max"],
            value=car_info["year_max"], step=1
        )
        mileage = st.number_input(
            "Mileage (km)", min_value=car_info["mileage_min"], max_value=car_info["mileage_max"],
            value=car_info["mileage_min"], step=1000
        )
        fuel = st.selectbox("Fuel Type", car_info["fuel"])

    with col2:
        transmission = st.selectbox("Transmission", car_info["transmission"])
        condition = st.selectbox("Condition", car_info["condition"])
        color = st.selectbox("Color", car_info["color"])

    submitted = st.form_submit_button("Predict Price")

# ----------------------------------------------------------
# Run BOTH models on submission and show results side by side
# ----------------------------------------------------------
if submitted:
    new_car = pd.DataFrame([{
        "company name": company_name,
        "car model": car_model,
        "year": year,
        "mileage": mileage,
        "fuel": fuel,
        "transmission": transmission,
        "condition": condition,
        "color": color
    }])

    # Predict with both models -- same input, two different pipelines
    linear_prediction = linear_model.predict(new_car)[0]
    tree_prediction = tree_model.predict(new_car)[0]

    st.subheader("💰 Predicted Prices")
    col1, col2 = st.columns(2)

    with col1:
        st.success(f"**Linear Regression**\n\n### {linear_prediction:,.0f} PKR")

    with col2:
        st.success(f"**Decision Tree**\n\n### {tree_prediction:,.0f} PKR")

    difference = abs(linear_prediction - tree_prediction)
    st.caption(f"Difference between the two models: {difference:,.0f} PKR")