# Bank Customer Churn Prediction Engine

An enterprise-grade, object-oriented Machine Learning pipeline designed to analyze retail banking customer demographics, execute automated feature engineering, and train predictive ensemble models to forecast customer attrition risk.

---

## 📊 Overview & Business Value
Customer churn is a critical metric in retail banking. Retaining existing customers is significantly more cost-effective than acquiring new ones. This predictive engine processes financial and demographic indicators (Credit Score, Balance, Tenure, Geography, Activity status) to flag high-risk customers, allowing banking institutions to take proactive retention measures.

---

## ⚙️ Architecture & Pipeline Overview

1. **Data Ingestion Module:** Standardized processing of raw banking datasets (`Bank_Customers_Sample_Data.csv`).
2. **Preprocessing Engine:** Automated drop of non-predictive administrative keys (`CustomerId`, `Surname`), binary encoding for gender, and One-Hot Encoding for geographical nominal variables.
3. **Feature Scaling & Splitting:** Stratified 80/20 train-test split coupled with standard feature normalization (`StandardScaler`).
4. **Predictive Modeling:** Ensembled **Random Forest Classifier** configured for robust binary classification.
5. **Evaluation Engine:** Precision, Recall, Accuracy, and Confusion Matrix generation.

---

## 🚀 Installation & Local Setup

### Prerequisites
* Python 3.10+
* Virtual Environment (Optional but recommended)

### Clone Repository & Install Dependencies
```bash
git clone [https://github.com/YOUR_GITHUB_USERNAME/Bank-Customer-Churn-Prediction.git](https://github.com/YOUR_GITHUB_USERNAME/Bank-Customer-Churn-Prediction.git)
cd Bank-Customer-Churn-Prediction
pip install pandas numpy scikit-learn
