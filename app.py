import streamlit as st
import joblib
import numpy as np

# Load saved model
model = joblib.load(r"C:\Users\RYAN T\Documents\Heart disease\heart_disease_model.pkl")
scaler = joblib.load(r"C:\Users\RYAN T\Documents\Heart disease\scaler.pkl")

st.title("Heart Disease Prediction System")

st.write("Enter patient health information")

# User inputs
age = st.number_input("Age", 20, 100)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0,1])
cp = st.selectbox("Chest Pain Type", [0,1,2,3])
bp = st.number_input("Resting Blood Pressure")
chol = st.number_input("Cholesterol Level")
fbs = st.selectbox("Fasting Blood Sugar >120", [0,1])
ecg = st.selectbox("Resting ECG", [0,1,2])
hr = st.number_input("Maximum Heart Rate")
exang = st.selectbox("Exercise Induced Angina", [0,1])
oldpeak = st.number_input("ST Depression")
slope = st.selectbox("ST Slope", [0,1,2])

# Prediction button
if st.button("Predict"):

    patient_data = np.array([[age,sex,cp,bp,chol,fbs,ecg,hr,exang,oldpeak,slope]])

    patient_data = scaler.transform(patient_data)

    prediction = model.predict(patient_data)

    if prediction[0] == 1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Heart Disease")
