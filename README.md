# Bank Customer Churn Prediction

A simple yet structured Machine Learning project that predicts whether a bank customer is likely to leave (churn) based on their demographic and financial profile. 

Built using Python, Pandas, and Scikit-Learn with an Object-Oriented approach so the code stays clean and easy to maintain.

---

## What This Project Does

In retail banking, keeping an existing customer is way cheaper than acquiring a new one. This script takes raw customer data (credit score, balance, age, active status, location) and runs it through a trained **Random Forest Classifier** to spot churn risk early.

### Features
* **Clean OOP Pipeline:** Code is organized into a single `ChurnPredictionPipeline` class instead of a loose script.
* **Automated Data Preprocessing:** Automatically drops irrelevant IDs, maps binary categories, and applies One-Hot Encoding on geography.
* **Feature Scaling:** Uses `StandardScaler` to handle varying numerical ranges (like salary vs. age).
* **Model Evaluation:** Prints out Accuracy, Confusion Matrix, and Precision/Recall metrics after training.

---

## Project Structure

```text
├── Bank_Customer_Churn_Prediction.py    # Main ML pipeline code
├── Bank_Customers_Sample_Data.csv      # Customer dataset
├── README.md                           # Project documentation
└── .gitignore                          # Excluded files
