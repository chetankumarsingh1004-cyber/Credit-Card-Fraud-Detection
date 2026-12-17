
# Credit Card Fraud Detection Using Machine Learning

An end-to-end Machine Learning project designed to identify fraudulent credit card transactions using classification algorithms and techniques for handling highly imbalanced datasets.

The project focuses on detecting suspicious transactions while minimizing incorrect predictions and improving fraud detection performance.

# Live Demo
Click here to try the Project:
https://credit-card-fraud-detection-am73.onrender.com

# Problem Statement

Credit card fraud is a major challenge in digital financial transactions. Financial institutions process thousands of transactions, and identifying fraudulent activities accurately is difficult because fraudulent transactions represent only a small fraction of total transactions.

Traditional detection methods may fail to identify complex fraud patterns, resulting in financial losses.

# Proposed Solution

This project uses Machine Learning classification algorithms to distinguish between legitimate and fraudulent credit card transactions.

It applies data preprocessing, feature scaling, and **SMOTE (Synthetic Minority Over-sampling Technique)** to address class imbalance and improve the model's ability to learn fraudulent transaction patterns.

The trained model can be integrated into a Flask web application for interactive fraud prediction.

# Key Features

- **Fraud Detection:** Classifies transactions as legitimate or fraudulent.
- **Data Preprocessing:** Handles data preparation and feature scaling.
- **Imbalanced Dataset Handling:** Uses SMOTE to address class imbalance.
- **Machine Learning Models:** Experiments with Logistic Regression, Random Forest, and XGBoost.
- **Model Evaluation:** Evaluates performance using classification metrics.
- **Web Deployment:** Provides a Flask-based interface for making predictions.

# Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Advanced ML | XGBoost |
| Imbalanced Data | SMOTE, Imbalanced-learn |
| Web Framework | Flask |

# Dataset Information

The project uses a credit card transaction dataset containing legitimate and fraudulent transactions.

Important features include:

- V1 to V28: Anonymized transaction features obtained through PCA transformation.
- Amount: Transaction amount.
- Class: Target variable.

Target Variable:

| Class | Meaning |
| 0 | Legitimate Transaction |
| 1 | Fraudulent Transaction |

# Machine Learning Workflow

1. Data Collection: Load the credit card transaction dataset.
2. Exploratory Data Analysis: Analyze transaction patterns and class distribution.
3. Data Preprocessing: Prepare features and target variables.
4. Feature Scaling:Scale relevant numerical features.
5. Train-Test Split: Split data into training and testing sets while preserving class distribution.
6. Handling Class Imbalance: Apply SMOTE to the training data.
7. Model Training: Train and compare classification algorithms.
8. Model Evaluation:Evaluate models using precision, recall, F1-score, confusion matrix, and ROC-AUC.
9. Deployment: Integrate the selected trained model into a Flask application.

# Machine Learning Algorithms

The project explores the following algorithms:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

These models are evaluated to understand their effectiveness in detecting fraudulent transactions.

# Web Application

The project includes a Flask-based web interface that allows users to interact with the trained fraud detection model and obtain predictions.

Users can submit transaction information and receive a prediction indicating whether the transaction is legitimate or potentially fraudulent.

# Installation and Setup

1. Clone the Repository

bash
git clone YOUR_REPOSITORY_URL
cd Credit-Card-Fraud-Detection


 2. Create a Virtual Environment

bash
python -m venv venv


Activate on Windows:

bash
venv\Scripts\activate


3. Install Dependencies
bash
pip install -r requirements.txt

 4. Run the Application

bash
python app.py


Open the local URL displayed in your terminal to access the application.

# Project Objectives

- Build a machine learning system for credit card fraud detection.
- Understand and handle highly imbalanced datasets.
- Explore classification algorithms and compare their performance.
- Apply SMOTE to improve minority-class learning.
- Develop a practical web interface for fraud prediction.

 # Future Improvements

- Improve fraud detection using advanced ensemble learning.
- Incorporate explainable AI techniques.
- Optimize prediction performance.
- Explore real-time transaction monitoring.
- Improve the web application's user experience.



B.Tech – Artificial Intelligence and Data Science

GitHub: [chetankumarsingh-cyber](https://github.com/chetankumarsingh-cyber)

---

⭐ If you find this project useful, consider giving the repository a star!
