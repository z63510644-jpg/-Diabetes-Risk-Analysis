# Diabetes Risk Analysis

A bilingual (English/Arabic) educational Streamlit application demonstrating diabetes-related classification with machine learning.

## What the app does
- Collects the eight input features used by the bundled model.
- Compares Logistic Regression, Random Forest, SVM, KNN, Decision Tree, and Gradient Boosting.
- Selects a model using 5-fold cross-validation on the training split only.
- Calibrates the selected model using training data only.
- Evaluates the final calibrated model once on a held-out test split.
- Displays a calibrated model-estimated percentage, Low / Moderate / High presentation band, and general educational recommendations.
- Includes bilingual UI and illustrative demo profiles.

## Critical dataset limitation
The Pima Indians Diabetes dataset has 768 records from women aged 21+ of Pima heritage. It is a narrow historical cohort and is not representative of all genders, ethnicities, ages, or populations. The percentage is conditioned on this dataset and must not be interpreted as a validated personal probability, a prediction of future diabetes onset, or a medical diagnosis.

The target label is a binary outcome in the dataset. The app uses the calibrated probability of the positive dataset label, not a clinically validated risk calculator. Low / Moderate / High cutoffs (below 30%, 30–60%, 60%+) are display bands only, not clinical thresholds.

The glucose feature is a 2-hour oral glucose tolerance measurement, not fasting glucose. Zero values for Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as missing and imputed inside the training pipeline. Preprocessing is fitted inside cross-validation to avoid leakage.

## Features
Pregnancies; 2-hour glucose; diastolic blood pressure; triceps skinfold; 2-hour serum insulin; BMI; diabetes pedigree function; age.

## Run locally
~~~bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

## Train and evaluate
~~~bash
python train_evaluate.py
~~~
Uses a stratified 80/20 split (seed 42), 5-fold CV on training only, and a separate held-out test set. Reports Accuracy, Precision, Recall, F1, ROC-AUC, and Brier score. Test data is not used for selection or calibration.

## Tests
~~~bash
python -m unittest -v test_ml_model.py
python -m unittest -v test_cases.py
~~~

## Data source
Pima Indians Diabetes dataset mirror, npradaschnor/Pima-Indians-Diabetes-Dataset/diabetes.csv, originally attributed to the National Institute of Diabetes and Digestive and Kidney Diseases and distributed through the UCI Machine Learning Repository. Source mirror: https://github.com/npradaschnor/Pima-Indians-Diabetes-Dataset

## Safety
Academic demonstration only, not a medical device. Do not use it to diagnose, rule out diabetes, make treatment decisions, or delay medical care. A qualified healthcare professional can recommend confirmatory testing and interpret results in context.

