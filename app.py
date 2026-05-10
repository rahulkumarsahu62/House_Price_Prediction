import streamlit as st
import numpy as np
import pickle

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("🏠 House Price Prediction App")

MedInc = st.number_input("Median Income", value=3.0)
HouseAge = st.number_input("House Age", value=20.0)
AveRooms = st.number_input("Average Rooms", value=5.0)
AveBedrooms = st.number_input("Average Bedrooms", value=1.0)
Population = st.number_input("Population", value=1000.0)
AveOccupation = st.number_input("Average Occupants", value=3.0)
Latitude = st.number_input("Latitude", value=34.0)
Longitude = st.number_input("Longitude", value=-118.0)

if st.button("Predict Price"):
    user_data = np.array([[MedInc, HouseAge, AveRooms, AveRooms,Population, AveOccupation, Latitude, Longitude]])
    user_data_scaled = scaler.transform(user_data)
    prediction = model.predict(user_data_scaled)

    st.success(f"Predicted House Price: ${prediction[0]*100000:,.2f}")
