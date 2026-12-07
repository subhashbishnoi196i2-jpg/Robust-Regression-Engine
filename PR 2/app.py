import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

path = Path(__file__).resolve().parent
model = joblib.load(path / "house_model.pkl")

st.title("Robust Regression Engine")
st.write("House Price Prediction using Tuned RBF SVR")

area = st.number_input("Area (sqft)", 500, 3776, 1700)
bedrooms = st.number_input("Bedrooms", 1, 7, 3)
bathrooms = st.number_input("Bathrooms", 1, 6, 3)
location = st.slider("Location Score", 1.0, 10.0, 6.5)
age = st.number_input("Property Age (years)", 1, 80, 20)
distance = st.number_input("Distance from City (km)", 1.0, 38.7, 13.0)
school = st.selectbox("Near School", ["Yes", "No"])
metro = st.selectbox("Near Metro", ["Yes", "No"])
crime = st.slider("Crime Rate Index", 0.5, 12.0, 4.2)
year = st.number_input("Sale Year", 2010, 2023, 2023)
month = st.slider("Sale Month", 1, 12, 6)

if st.button("Predict House Price"):
    data = pd.DataFrame({
        "area_sqft": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "location_score": [location],
        "property_age": [age],
        "distance_city_km": [distance],
        "near_school": [int(school == "Yes")],
        "near_metro": [int(metro == "Yes")],
        "crime_rate_index": [crime],
        "sale_year": [year],
        "sale_month": [month]
    })

    price = model.predict(data)[0]
    st.success(f"Estimated House Price: ₹{price:,.2f}")
    st.caption("Academic model estimate, not a professional property valuation.")
