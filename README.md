# Diabetes Prediction Using Machine Learning

## Abstract

Diabetes is a chronic disease that affects millions of people worldwide. Early detection and prediction of diabetes can help patients receive timely medical treatment and reduce health complications. This project develops a machine learning-based diabetes prediction system using the Pima Indians Diabetes Dataset. Two supervised learning algorithms, Logistic Regression and Random Forest, are trained and evaluated to determine the most suitable model for diabetes prediction.

## Introduction

Machine Learning has become an important tool in healthcare for disease prediction and diagnosis. Diabetes prediction is one of the most common applications of machine learning in the medical field. This project uses patient medical data to predict whether a person is diabetic or non-diabetic.

## Problem Statement

To develop a machine learning model capable of predicting diabetes based on patient health parameters.

## Objectives

* Load and analyze the diabetes dataset.
* Perform data preprocessing.
* Train multiple machine learning models.
* Compare model performances.
* Select the best-performing model.
* Predict diabetes for new patient records.

## Dataset Information

Dataset Name: Pima Indians Diabetes Dataset

Features:

* Pregnancies
* Glucose
* BloodPressure
* SkinThickness
* Insulin
* BMI
* DiabetesPedigreeFunction
* Age

Target Variable:

* Outcome (0 = Non-Diabetic, 1 = Diabetic)

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Joblib
* VS Code

## Methodology

### Step 1: Data Collection

The diabetes dataset is collected and stored in CSV format.

### Step 2: Data Loading

The dataset is loaded using Pandas.

### Step 3: Data Preprocessing

* Feature selection
* Data scaling using StandardScaler
* Train-test splitting

### Step 4: Model Training

Two machine learning models are trained:

1. Logistic Regression
2. Random Forest

### Step 5: Model Evaluation

Models are evaluated using:

* Accuracy Score
* Confusion Matrix
* Classification Report

### Step 6: Model Comparison

The accuracy of both models is compared using a graphical representation.

### Step 7: Model Saving

Trained models are stored using Joblib for future predictions.

## Results

The Random Forest model achieved higher accuracy than Logistic Regression and was selected as the best model.

Generated Outputs:

* Logistic Regression Confusion Matrix
* Random Forest Confusion Matrix
* Model Accuracy Comparison Graph

## Conclusion

The project successfully predicts diabetes using machine learning techniques. Multiple models were trained and evaluated, and the best-performing model was identified based on accuracy. The system demonstrates the effectiveness of machine learning in healthcare prediction tasks.

## Future Scope

* Web application deployment using Flask or Streamlit
* Integration with healthcare systems
* Use of advanced ensemble methods
* Real-time diabetes prediction system
