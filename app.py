import streamlit as st
import pandas as pd
import joblib

# 1. Load the saved assets efficiently
# NO BLACK BOX: @st.cache_resource tells Streamlit: "Run this function once when the app starts, 
# keep the results in memory, and skip this function on future button clicks."
@st.cache_resource
def load_assets():
    model = joblib.load('churn_rf_model.pkl')
    scaler = joblib.load('churn_scaler.pkl')
    expected_cols = joblib.load('model_columns.pkl')
    return model, scaler, expected_cols

model, scaler, expected_cols = load_assets()

# 2. Build the Web Interface
st.title("Telco Customer Churn Predictor 📉")
st.markdown("Enter customer details below to predict if they will cancel their service.")

# Create input widgets
tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=150.0, value=50.0)
total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

# 3. The Prediction Logic
if st.button("Predict Churn Risk"):
    
    # Step A: Create a dictionary matching our expected columns, initially filled with 0s.
    input_dict = {col: 0 for col in expected_cols}
    
    # Step B: Insert the user's numerical inputs
    input_dict['tenure'] = tenure
    input_dict['MonthlyCharges'] = monthly_charges
    input_dict['TotalCharges'] = total_charges
    
    # Step C: Handle the One-Hot Encoding for Contract manually
    # Remember drop_first=True? If Month-to-month, both stay 0.
    if contract == "One year" and 'Contract_One year' in expected_cols:
        input_dict['Contract_One year'] = 1
    elif contract == "Two year" and 'Contract_Two year' in expected_cols:
        input_dict['Contract_Two year'] = 1
        
    # Step D: Convert to a Pandas DataFrame in the EXACT column order the model expects
    input_df = pd.DataFrame([input_dict])[expected_cols]
    
    # Step E: Scale the numeric inputs using our saved scaler
    input_df[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(
        input_df[['tenure', 'MonthlyCharges', 'TotalCharges']]
    )
    
    # Step F: Predict!
    # model.predict_proba returns [Probability of 0, Probability of 1]. We want index 1 (Churn).
    probability = model.predict_proba(input_df)[0][1]
    
    # Display results beautifully
    st.subheader("Prediction Result:")
    if probability > 0.5:
        st.error(f"High Risk of Churn! (Probability: {probability:.2%})")
    else:
        st.success(f"Customer is likely to stay. (Churn Risk: {probability:.2%})")