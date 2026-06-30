import streamlit as st
import pandas as pd
import joblib
import json

# ----------------------------------------------------------
# Page setup
# ----------------------------------------------------------
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

st.title("🚗 Pakistani Used Car Price Predictor")
st.write("Select your car's brand and model first — the remaining options will automatically "
         "narrow down to only what's realistic for that specific car.")

# ----------------------------------------------------------
# Load the trained model and the NESTED options hierarchy
# (cached so they only load once, not on every interaction)
# ----------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("car_price_model.pkl")

@st.cache_data
def load_hierarchy():
    with open("car_options_hierarchy.json", "r") as f:
        return json.load(f)

model = load_model()
hierarchy = load_hierarchy()

# ----------------------------------------------------------
# STEP 1: Company Name dropdown (outside the form, so it can
# trigger the next dropdown to update immediately)
# ----------------------------------------------------------
company_name = st.selectbox("Company Name", sorted(hierarchy.keys()))

# ----------------------------------------------------------
# STEP 2: Car Model dropdown — only shows models that belong
# to the company selected above
# ----------------------------------------------------------
available_models = sorted(hierarchy[company_name].keys())
car_model = st.selectbox("Car Model", available_models)

# ----------------------------------------------------------
# STEP 3: Pull this specific company+model's real characteristics
# ----------------------------------------------------------
car_info = hierarchy[company_name][car_model]

# ----------------------------------------------------------
# STEP 4: Remaining inputs, all filtered to only valid options
# for this exact company + model combination
# ----------------------------------------------------------
with st.form("car_form"):
    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input(
            "Year",
            min_value=car_info["year_min"],
            max_value=car_info["year_max"],
            value=car_info["year_max"],
            step=1
        )
        mileage = st.number_input(
            "Mileage (km)",
            min_value=car_info["mileage_min"],
            max_value=car_info["mileage_max"],
            value=car_info["mileage_min"],
            step=1000
        )
        fuel = st.selectbox("Fuel Type", car_info["fuel"])

    with col2:
        transmission = st.selectbox("Transmission", car_info["transmission"])
        condition = st.selectbox("Condition", car_info["condition"])
        color = st.selectbox("Color", car_info["color"])

    submitted = st.form_submit_button("Predict Price")

# ----------------------------------------------------------
# Run prediction when the form is submitted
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

    predicted_price = model.predict(new_car)[0]

    st.success(f"### Estimated Price: {predicted_price:,.0f} PKR")
    st.caption("This is an estimate based on historical listing data and should be used as a reference, not a final valuation.")

    if len(car_info["fuel"]) == 1 and len(car_info["color"]) <= 2:
        st.info("ℹ️ This car model has very few listings in the training data, "
                "so the prediction may be less reliable than for popular models.")