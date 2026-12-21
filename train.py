
# GharQeemat - Property Price Prediction
# This file cleans the data, trains ML models,
# compares their performance, and saves the best model.

import os
import joblib
import numpy as np
import pandas as pd

from load_data import load_data

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================
# PERSON 2: DATA PREPARATION AND PREPROCESSING
# =====================================================

# STEP 1: Load the dataset
print("Loading dataset...")
df = load_data()

print("\nOriginal dataset shape:", df.shape)


# STEP 2: Keep only properties that are for sale
df = df[df["purpose"] == "For Sale"].copy()


# STEP 3: Remove duplicate records
df = df.drop_duplicates()


# STEP 4: Convert numerical columns into numeric format
numeric_columns = ["price", "Total_Area", "bedrooms", "baths"]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# STEP 5: Remove rows with invalid target prices or areas
df = df.dropna(subset=["price", "Total_Area"])

df = df[
    (df["price"] > 0) &
    (df["Total_Area"] > 0)
]


# STEP 6: Clean categorical columns
categorical_columns = [
    "property_type",
    "city",
    "location",
    "province_name"
]

for column in categorical_columns:
    df[column] = df[column].replace(r"^\s*$", np.nan, regex=True)

print("\nDataset shape after cleaning:", df.shape)


# STEP 7: Select input features (X) and target (y)
# X contains the information used to make predictions.
# y contains the actual property prices we want to predict.

features = [
    "property_type",
    "city",
    "location",
    "province_name",
    "Total_Area",
    "bedrooms",
    "baths"
]

X = df[features]
y = df["price"]

print("\nInput features:", features)
print("Target: price")


# STEP 8: Divide data into training and testing sets
# 80% is used for training and 20% for final testing.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 9: Define numerical and categorical features

numeric_features = [
    "Total_Area",
    "bedrooms",
    "baths"
]

categorical_features = [
    "property_type",
    "city",
    "location",
    "province_name"
]


# STEP 10: Prepare numerical data
# Missing values are filled with the median.
# StandardScaler puts numerical features on a similar scale.

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# STEP 11: Prepare categorical data
# Missing values are filled with the most common value.
# OneHotEncoder converts text categories into numerical columns.

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=20
    ))
])


# STEP 12: Combine both preprocessing processes

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# =====================================================
# PERSON 3: MODEL TRAINING AND EVALUATION
# =====================================================

# STEP 13: Create machine learning pipelines
# Each pipeline performs preprocessing first,
# then trains its machine learning model.

ridge_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=50,
        random_state=42,
        n_jobs=-1
    ))
])


# STEP 14: Define hyperparameters for GridSearchCV

ridge_parameters = {
    "model__alpha": [1, 10, 100]
}

forest_parameters = {
    "model__max_depth": [15, 25],
    "model__min_samples_leaf": [2, 5]
}


# STEP 15: Train and tune Ridge Regression

print("\nTraining Ridge Regression...")

ridge_search = GridSearchCV(
    ridge_pipeline,
    ridge_parameters,
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

ridge_search.fit(X_train, y_train)

print("Best Ridge parameters:", ridge_search.best_params_)
print("Ridge cross-validation MAE:", -ridge_search.best_score_)


# STEP 16: Train and tune Random Forest

print("\nTraining Random Forest...")

forest_search = GridSearchCV(
    forest_pipeline,
    forest_parameters,
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

forest_search.fit(X_train, y_train)

print("Best Random Forest parameters:", forest_search.best_params_)
print("Random Forest cross-validation MAE:", -forest_search.best_score_)


# STEP 17: Select the model with the lower MAE

if ridge_search.best_score_ > forest_search.best_score_:
    best_model = ridge_search.best_estimator_
    best_model_name = "Ridge Regression"
else:
    best_model = forest_search.best_estimator_
    best_model_name = "Random Forest"

print("\nBest model selected:", best_model_name)


# STEP 18: Evaluate the selected model on the test data

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n========== FINAL MODEL RESULTS ==========")
print("Selected model:", best_model_name)
print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)
print("R-squared (R2):", r2)


# STEP 19: Save the best trained pipeline

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/best_model.joblib", compress=3)

print("\nBest model saved successfully!")
print("Location: models/best_model.joblib")
