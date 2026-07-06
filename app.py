import streamlit as st
import numpy as np
import pandas as pd
import pickle
from tensorflow.keras.models import load_model

# ---------- Page Config ----------
st.set_page_config(page_title="Bank Churn Predictor", layout="centered")
st.title("🏦 Bank Customer Churn Prediction")
st.markdown("Customer details enter karein aur churn probability check karein.")

# ---------- Load Model & Scaler ----------
@st.cache_resource
def load_artifacts():
    model = load_model('bank_churn_ann_model.h5')
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_artifacts()

# ---------- Feature Columns (Training ke waqt jaisa order) ----------
# Ye wohi 11 columns hain jo aap ne training mein X me banaye the.
feature_columns = [
    'credit_score', 'age', 'tenure', 'balance', 'products_number',
    'credit_card', 'active_member', 'estimated_salary',
    'country_Germany', 'country_Spain', 'gender_Male'
]

num_cols = ['credit_score', 'age', 'tenure', 'balance', 'products_number', 'estimated_salary']

# ---------- User Input Form ----------
with st.form("prediction_form"):
    st.subheader("👤 Customer Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        tenure = st.number_input("Tenure (years with bank)", min_value=0, max_value=10, value=5)
        balance = st.number_input("Account Balance", min_value=0.0, value=50000.0)
    
    with col2:
        products_number = st.selectbox("Number of Products", [1, 2, 3, 4], index=0)
        credit_card = st.selectbox("Has Credit Card?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        active_member = st.selectbox("Is Active Member?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)
    
    # Categorical inputs
    geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    
    submitted = st.form_submit_button("🔮 Predict Churn")

# ---------- Prediction Logic ----------
if submitted:
    # 1. Input data ko DataFrame mein convert karein
    input_data = pd.DataFrame({
        'credit_score': [credit_score],
        'age': [age],
        'tenure': [tenure],
        'balance': [balance],
        'products_number': [products_number],
        'credit_card': [credit_card],
        'active_member': [active_member],
        'estimated_salary': [estimated_salary],
        'country': [geography],
        'gender': [gender]
    })
    
    # 2. Categorical columns ko one-hot encode karein (training ke waqt jaisa)
    input_data = pd.get_dummies(input_data, columns=['country', 'gender'], drop_first=True)
    
    # 3. Missing columns add karein (agar koi column missing ho to 0 daal dein)
    for col in feature_columns:
        if col not in input_data.columns:
            input_data[col] = 0
    
    # 4. Columns ko same order mein arrange karein
    input_data = input_data[feature_columns]
    
    # 5. Numerical columns ko scale karein
    input_data[num_cols] = scaler.transform(input_data[num_cols])
    
    # 6. Prediction
    prediction_prob = model.predict(input_data)[0][0]
    prediction = 1 if prediction_prob > 0.5 else 0
    
    # 7. Result Display
    st.divider()
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Churn Probability", f"{prediction_prob:.2%}")
        # Progress bar (confidence)
        confidence = float(prediction_prob if prediction_prob > 0.5 else 1 - prediction_prob)
        st.progress(confidence)
    
    with col2:
        if prediction == 1:
            st.error("⚠️ Customer is likely to CHURN")
            st.balloons()
        else:
            st.success("✅ Customer is likely to STAY")
    
    # Extra: Raw input data (debugging ke liye)
    with st.expander("🔍 Raw Scaled Input (Feature Values)"):
        st.dataframe(input_data)