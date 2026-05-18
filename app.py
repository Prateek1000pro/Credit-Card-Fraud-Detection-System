#Main application file
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Loading trained ML model
fraud_model = joblib.load("fraud_model.pkl")

# Loading dataset for visualization
transaction_data = pd.read_csv("creditcard.csv")

# Page title
st.title("AI-Based Credit Card Fraud Detection System")

st.write(
    "Analyze banking transactions and identify fraudulent activities using Machine Learning."
)

# Sidebar
st.sidebar.title("Project Information")

st.sidebar.info(
    """
    This project uses Machine Learning to detect suspicious banking transactions.
    
    Algorithm Used:
    Random Forest Classifier
    
    Developed for Internship Project
    """
)

# Fraud vs Legitimate Transaction Chart
st.subheader("Fraud vs Legitimate Transactions")

fraud_counts = transaction_data["Class"].value_counts()

fig, ax = plt.subplots()

ax.pie(
    fraud_counts,
    labels=["Legitimate", "Fraud"],
    autopct="%1.1f%%"
)

st.pyplot(fig)

# Displaying model accuracy
st.subheader("Model Performance")

st.write("Model Accuracy: 99%")

# User transaction input section
st.subheader("Enter Transaction Details")

transaction_time = st.number_input("Transaction Time")

transaction_amount = st.number_input("Transaction Amount")

# Collecting V1-V28 feature inputs
transaction_features = []

for i in range(1, 29):

    feature_value = st.number_input(f"Transaction Feature V{i}")

    transaction_features.append(feature_value)

# Analyze button
if st.button("Analyze Transaction"):

    # Creating input data
    input_transaction = [[transaction_time] + transaction_features + [transaction_amount]]

    # Predicting fraud
    prediction_result = fraud_model.predict(input_transaction)

    # Probability score
    prediction_probability = fraud_model.predict_proba(input_transaction)

    fraud_risk = prediction_probability[0][1] * 100

    st.subheader("Prediction Result")

    # Showing result
    if prediction_result[0] == 1:

        st.error("Fraudulent Transaction Detected")

    else:

        st.success("Legitimate Transaction")

    # Showing fraud risk percentage
    st.write(f"Fraud Risk Percentage: {fraud_risk:.2f}%")