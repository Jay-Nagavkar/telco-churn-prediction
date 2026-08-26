# 📉 Telco Customer Churn Prediction & Explainability

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit_Learn-orange)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit-red)

## 📌 The Business Problem
Customer acquisition is 5x more expensive than customer retention. In the telecommunications industry, blindly sending retention offers to every customer wastes money, while missing true churners results in lost recurring revenue. 

This project builds an end-to-end Machine Learning pipeline to predict customer churn, prioritizing **Recall** to catch at-risk customers, and utilizing **SHAP Game Theory** to explain *why* they are leaving so marketing teams can take targeted action.


## 🧠 Project Architecture

1. **Data Ingestion & Cleaning:** Handled missing billing data with domain-aware zero-imputation.
2. **Exploratory Data Analysis (EDA):** Identified severe class imbalance (73% Stay / 27% Churn) and mapped correlation between Month-to-Month contracts and churn rates.
3. **Feature Engineering:** Applied One-Hot Encoding for categorical variables and MinMax Scaling for continuous numericals.
4. **Handling Imbalance:** Implemented **SMOTE** (Synthetic Minority Over-sampling Technique) on the training set to prevent the Accuracy Paradox and Data Leakage.
5. **Model Training:** Evaluated Logistic Regression (baseline) against **Random Forest** (ensemble). 
6. **Model Evaluation:** Bypassed raw accuracy to focus on the **Confusion Matrix** and **Recall**, minimizing costly False Negatives.
7. **Deployment:** Serialized the model, scaler, and schema using `joblib` and built an interactive frontend using `Streamlit`.

## ⚙️ How to Run Locally

Want to run the Streamlit app on your own machine? Follow these steps:

**1. Clone the repository**
```bash
git clone (https://github.com/Jay-Nagavkar/telco-churn-prediction.git)
cd telco-churn-prediction
