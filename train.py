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

print("\n========== DATA LOADING ==========")

print("Loading dataset...")
df = load_data()

print("Original dataset shape:", df.shape)

original_records = len(df)


# STEP 2: Keep only properties that are for sale

df = df[df["purpose"] == "For Sale"].copy()

sale_records = len(df)

print("\nRecords after filtering For Sale:", sale_records)


# STEP 3: Remove duplicate records

df = df.drop_duplicates()

duplicate_records = sale_records - len(df)

print("Duplicate records removed:", duplicate_records)


# STEP 4: Convert numerical columns into numeric format

numeric_columns = ["price", "Total_Area", "bedrooms", "baths"]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# STEP 5: Remove rows with invalid target prices or areas

before_validation = len(df)

df = df.dropna(subset=["price", "Total_Area"])

df = df[
    (df["price"] > 0) &
    (df["Total_Area"] > 0)
].copy()

invalid_records = before_validation - len(df)

print("Invalid records removed:", invalid_records)
print("Dataset shape after cleaning:", df.shape)
print("Total records removed during cleaning:", original_records - len(df))


# STEP 6: Clean categorical columns

categorical_columns = [
    "property_type",
    "city",
    "location",
    "province_name"
]

for column in categorical_columns:
    df[column] = df[column].replace(r"^\s*$", np.nan, regex=True)


# =====================================================
# STEP 7: SELECT INPUT FEATURES AND TARGET
# =====================================================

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

print("\n========== FEATURE SELECTION ==========")

print("Input features:", features)
print("Number of input features:", len(features))
print("Target variable: price")


# =====================================================
# STEP 8: TRAIN-TEST SPLIT
# =====================================================

# 80% is used for training and 20% for final testing.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n========== TRAIN-TEST SPLIT ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training percentage: 80%")
print("Testing percentage: 20%")


# =====================================================
# STEP 9: DEFINE NUMERICAL AND CATEGORICAL FEATURES
# =====================================================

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


# STEP 10: PREPARE NUMERICAL DATA

# Missing values are filled with the median.
# StandardScaler puts numerical features on a similar scale.

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# STEP 11: PREPARE CATEGORICAL DATA

# Missing values are filled with the most common value.
# OneHotEncoder converts text categories into numerical columns.

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=20
    ))
])


# STEP 12: COMBINE PREPROCESSING PROCESSES

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# =====================================================
# PERSON 3: MODEL TRAINING AND EVALUATION
# =====================================================

# STEP 13: CREATE MACHINE LEARNING PIPELINES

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


# STEP 14: DEFINE HYPERPARAMETERS FOR GRIDSEARCHCV

ridge_parameters = {
    "model__alpha": [1, 10, 100]
}

forest_parameters = {
    "model__max_depth": [15, 25],
    "model__min_samples_leaf": [2, 5]
}

cv_folds = 3

ridge_combinations = len(ridge_parameters["model__alpha"])

forest_combinations = (
    len(forest_parameters["model__max_depth"]) *
    len(forest_parameters["model__min_samples_leaf"])
)

print("\n========== HYPERPARAMETER SEARCH ==========")

print("Cross-validation folds:", cv_folds)
print("Ridge parameter combinations:", ridge_combinations)
print("Random Forest parameter combinations:", forest_combinations)

print(
    "Total cross-validation fits:",
    (ridge_combinations + forest_combinations) * cv_folds
)


# STEP 15: TRAIN AND TUNE RIDGE REGRESSION

print("\n========== RIDGE REGRESSION ==========")

print("Training Ridge Regression...")

ridge_search = GridSearchCV(
    ridge_pipeline,
    ridge_parameters,
    cv=cv_folds,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

ridge_search.fit(X_train, y_train)

ridge_cv_mae = -ridge_search.best_score_

print("Best Ridge parameters:", ridge_search.best_params_)
print("Best Ridge cross-validation MAE: PKR {:,.2f}".format(ridge_cv_mae))


# STEP 16: TRAIN AND TUNE RANDOM FOREST

print("\n========== RANDOM FOREST ==========")

print("Training Random Forest...")

forest_search = GridSearchCV(
    forest_pipeline,
    forest_parameters,
    cv=cv_folds,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

forest_search.fit(X_train, y_train)

forest_cv_mae = -forest_search.best_score_

print("Best Random Forest parameters:", forest_search.best_params_)
print("Best Random Forest cross-validation MAE: PKR {:,.2f}".format(forest_cv_mae))


# STEP 17: COMPARE AND SELECT THE BEST MODEL

print("\n========== MODEL COMPARISON ==========")

print("Ridge cross-validation MAE: PKR {:,.2f}".format(ridge_cv_mae))
print("Random Forest cross-validation MAE: PKR {:,.2f}".format(forest_cv_mae))

# Select the model with the lower cross-validation MAE.

if ridge_search.best_score_ > forest_search.best_score_:
    best_model = ridge_search.best_estimator_
    best_model_search = ridge_search
    best_model_name = "Ridge Regression"
    best_cv_mae = ridge_cv_mae
else:
    best_model = forest_search.best_estimator_
    best_model_search = forest_search
    best_model_name = "Random Forest"
    best_cv_mae = forest_cv_mae

print("\nSelected model:", best_model_name)
print("Selected model's best hyperparameters:", best_model_search.best_params_)
print("Selected model's cross-validation MAE: PKR {:,.2f}".format(best_cv_mae))


# =====================================================
# STEP 18: FINAL MODEL EVALUATION
# =====================================================

# The test dataset is used only after model selection.

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n========== FINAL TEST RESULTS ==========")

print("Selected model:", best_model_name)
print("Mean Absolute Error (MAE): PKR {:,.2f}".format(mae))
print("Mean Squared Error (MSE): {:,.2f}".format(mse))
print("Root Mean Squared Error (RMSE): PKR {:,.2f}".format(rmse))
print("R-squared (R2): {:.4f}".format(r2))


# =====================================================
# STEP 19: SAVE THE BEST TRAINED PIPELINE
# =====================================================

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/best_model.joblib", compress=3)

print("\n========== MODEL SAVING ==========")

print("Best model saved successfully!")
print("Location: models/best_model.joblib")

print("\n========== TRAINING COMPLETED ==========")
