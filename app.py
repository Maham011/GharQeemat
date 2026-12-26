
# GharQeemat - Property Price Predictor

import streamlit as st
import pandas as pd
import joblib
import os


# STEP 1: Page configuration

st.set_page_config(
    page_title="GharQeemat",
    page_icon="🏠",
    layout="centered"
)


# STEP 2: Application headings

st.title("🏠 GharQeemat")
st.subheader("Pakistan Property Price Predictor")

st.write(
    "Enter the details of a property below "
    "to get an estimated selling price."
)


# STEP 3: Load the saved machine learning model

model_path = "models/best_model.joblib"

if not os.path.exists(model_path):
    st.error("Trained model not found. Please run train.py first.")
    st.stop()

model = joblib.load(model_path)


# STEP 4: Get property details from the user

st.header("Enter Property Details")

property_type = st.text_input(
    "Property Type",
    placeholder="e.g. House, Flat, Upper Portion"
)

city = st.text_input(
    "City",
    placeholder="e.g. Lahore, Karachi, Islamabad"
)

location = st.text_input(
    "Location",
    placeholder="Enter the property location"
)

province_name = st.text_input(
    "Province",
    placeholder="e.g. Punjab, Sindh"
)

total_area = st.number_input(
    "Total Area (dataset units)",
    min_value=0.0,
    value=1000.0
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=0,
    step=1,
    value=3
)

baths = st.number_input(
    "Number of Bathrooms",
    min_value=0,
    step=1,
    value=2
)


# STEP 5: Predict the property price

if st.button("Predict Property Price"):

    if not property_type.strip() or not city.strip() or not location.strip() or not province_name.strip():
        st.warning("Please fill in all property details.")
    
    elif total_area <= 0:
        st.warning("Please enter a valid property area.")

    else:
        # Create a DataFrame containing user input

        input_data = pd.DataFrame([{
            "property_type": property_type.strip(),
            "city": city.strip(),
            "location": location.strip(),
            "province_name": province_name.strip(),
            "Total_Area": total_area,
            "bedrooms": bedrooms,
            "baths": baths
        }])

        # Use the trained model to predict the price

        prediction = model.predict(input_data)[0]

        # Display the predicted price

        st.success("Property Price Prediction")

        st.subheader(f"PKR {prediction:,.0f}")

        st.info(
            "This is an estimated price based on the "
            "historical property data used to train the model."
        )
