""" Bank Customer Churn Prediction Engine
Author: Khan Mustafa
Description: End-to-end machine learning pipeline for analyzing customer demographic data,
performing feature engineering, and training predictive models to forecast customer attrition 
risk within retail banking frameworks."""

import os
from typing import Tuple, Dict, Any
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


class ChurnPredictionPipeline:
    """Production-grade Machine Learning pipeline encapsulating data ingestion,
    preprocessing, feature encoding, scaling, model training, and performance evaluation."""

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.raw_data: pd.DataFrame = pd.DataFrame()
        self.processed_data: pd.DataFrame = pd.DataFrame()
        self.scaler: StandardScaler = StandardScaler()
        self.model: RandomForestClassifier = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )

    def load_data(self) -> pd.DataFrame:
        """Ingests the raw dataset from the specified file path into a pandas DataFrame."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Target data file absent at path: '{self.data_path}'")
        
        self.raw_data = pd.read_csv(self.data_path)
        print(f"[INFO] Ingestion successful. Records: {self.raw_data.shape[0]}, Features: {self.raw_data.shape[1]}")
        return self.raw_data

    def preprocess_features(self) -> pd.DataFrame:
        """Executes feature transformation, removes non-predictive identifiers,and applies structural 
        binary and one-hot encoding schemes."""
        if self.raw_data.empty:
            raise ValueError("Data pipeline uninitialized. Execute load_data() prior to preprocessing.")

        # Dropping non-predictive administrative identifiers
        dropped_columns = ['CustomerId', 'Surname']
        existing_drops = [col for col in dropped_columns if col in self.raw_data.columns]
        df_cleaned = self.raw_data.drop(columns=existing_drops)

        # Binary encoding for ordinal categorical attributes
        if 'Gender' in df_cleaned.columns:
            df_cleaned['Gender'] = df_cleaned['Gender'].map({'Female': 0, 'Male': 1})

        # One-Hot encoding for nominal geographical attributes
        if 'Geography' in df_cleaned.columns:
            df_cleaned = pd.get_dummies(df_cleaned, columns=['Geography'], drop_first=True)

        self.processed_data = df_cleaned
        print("[INFO] Preprocessing pipeline executed successfully.")
        return self.processed_data

    def train_and_evaluate(self) -> Dict[str, Any]:
        """Splits preprocessed data, normalizes numeric feature scales, 
        trains the Ensemble Random Forest model, and computes evaluation metrics."""
        if self.processed_data.empty:
            raise ValueError("Preprocessed dataset unavailable for training.")

        X = self.processed_data.drop(columns=['Exited'])
        y = self.processed_data['Exited']

        # Train-Test Split (80% Training, 20% Testing)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Standardizing numerical features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Model Training
        self.model.fit(X_train_scaled, y_train)
        y_pred = self.model.predict(X_test_scaled)

        # Performance Assessment
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=False)

        print("\nMODEL PERFORMANCE REPORT")
        print(f"Accuracy Score: {acc * 100:.2f}%\n")
        print("Confusion Matrix:")
        print(cm)
        print("\nClassification Metrics Breakdown:")
        print(report)
        print("\n")

        return {
            "accuracy": acc,
            "confusion_matrix": cm,
            "predictions": y_pred
        }


def main():
    """Execution entry point for the Churn Prediction Pipeline."""
    base_directory = os.path.dirname(os.path.abspath(__file__))
    dataset_file = os.path.join(base_directory, "Bank_Customers_Sample_Data.csv")

    try:
        pipeline = ChurnPredictionPipeline(data_path=dataset_file)
        pipeline.load_data()
        pipeline.preprocess_features()
        pipeline.train_and_evaluate()
    except Exception as error:
        print(f"[CRITICAL ERROR] Pipeline execution halted: {error}")


if __name__ == "__main__":
    main()