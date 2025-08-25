# app.py

import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load('fraud_model.pkl')

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
)

st.title("💳 Real-Time Fraud Detection")
st.markdown(
    """
    This app uses a machine learning model to predict whether a transaction is **fraudulent** or **legitimate**.
    """
)

# Create input fields for all V1 to V28 features
st.header("Input Transaction Data")

V_features = [f"V{i}" for i in range(1, 29)]
inputs = []

cols = st.columns(4)

# Create input fields in 4 columns
for idx, v in enumerate(V_features):
    with cols[idx % 4]:
        val = st.number_input(v, value=0.0, format="%.6f")
        inputs.append(val)

# Additional fields
hour = st.number_input("Hour of Day", min_value=0, max_value=23, value=12)
amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0)

# Transform Amount
amount_log = np.log1p(amount)

# Prepare features as numpy array
features = np.array(inputs + [hour, amount_log]).reshape(1, -1)

# Predict button
if st.button("Predict"):
    prediction = model.predict(features)
    prob = model.predict_proba(features)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ Fraudulent Transaction Detected!\n\nProbability of fraud: **{prob:.2%}**")
    else:
        st.success(f"✅ Legitimate Transaction.\n\nProbability of fraud: **{prob:.2%}**")

st.markdown("---")
st.caption("Built with Streamlit and XGBoost")
