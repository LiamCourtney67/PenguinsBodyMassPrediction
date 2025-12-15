# -*- coding: utf-8 -*-
"""
CMP310 Machine Learning Assessment
Body Mass Prediction on Modified Palmer Penguins Dataset
Author: Liam Courtney (2207057)
Date: Tue Apr 22 18:57:34 2025 (Original: Fri Apr  4 14:02:53 2025)
Note: Refined Version Only Containing Regression (See Other Files For Classification Attempts)
"""

# ================================================================================================
# IMPORTS – Libraries for regression models, preprocessing, evaluation, and visualisation
# ================================================================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import root_mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

# ================================================================================================
# LOAD AND INSPECT DATA - Load the modified penguins dataset and inspect structure and types
# ================================================================================================

data = pd.read_csv("modified_penguins.csv")

data.shape # Result: (444, 15)
data.info()
data.count()
data.dtypes

# Show all columns in head/tail
pd.set_option('display.max_columns', None)

data.head()
data.tail()

# Reset to not show all columns in head/tail
pd.reset_option('display.max_columns')

# ================================================================================================
# DATA CLEANSING – Remove single-value and irrelevant columns (e.g. IDs, date, comments)
# ================================================================================================

# Show how many unique values each column has (to identify constant columns)
data.nunique()

# Drop columns that only have a single unique value
data_cleaned = data.drop(columns=["Region", "Stage"])
data_cleaned.shape  # Result: (444, 13) – 2 features removed

# Show info to identify other irrelevant or empty columns
data_cleaned.info()
data_cleaned.head()

# Review 'Clutch Completion' to decide whether to drop – keep for now
print(data["Clutch Completion"].unique())  # Result: ['Yes', 'No']

# Drop columns that won't help prediction (IDs, dates, comments)
data_cleaned = data_cleaned.drop(columns=["Individual ID", "Date Egg", "Comments"])
data_cleaned.shape  # Result: (444, 10) – 3 more features removed

# ================================================================================================
# EXPLORATORY DATA ANALYSIS (EDA) – Focus on relationships with body mass (regression target)
# ================================================================================================

# ------------------------------------------------------------------------------------------------
# Missing Values – Check missing numeric values, to be replaced with mean in pre-processing
# ------------------------------------------------------------------------------------------------
missing_values = data_cleaned.isnull().sum()
print(missing_values)

missing_values.plot(kind="bar")
plt.title("Missing Values per Feature")
plt.ylabel("Count")
plt.show()

# ------------------------------------------------------------------------------------------------
# Unique Value Counts – Helps identify categorical or binary features for potential encoding
# ------------------------------------------------------------------------------------------------
unique_counts = data_cleaned.nunique()
print(unique_counts)

unique_counts.plot(kind="bar")
plt.title("Number of Unique Values per Feature")
plt.ylabel("Count")
plt.show()

# ------------------------------------------------------------------------------------------------
# Histograms – Visualise the distribution of each numeric feature
# ------------------------------------------------------------------------------------------------
data_cleaned.select_dtypes(include='number').hist(figsize=(12, 10), bins=20)
plt.suptitle("Distribution of Numeric Features", fontsize=16)
plt.show()

# ------------------------------------------------------------------------------------------------
# Boxplot (studyName) – Check if body mass varies by study to see if studyName can be removed
# ------------------------------------------------------------------------------------------------
sns.boxplot(data=data_cleaned, x='studyName', y='Body Mass (g)')
plt.title('Body Mass Distribution by Study Name')
plt.xlabel('Study Name')
plt.ylabel('Body Mass (g)')
plt.show()

# ------------------------------------------------------------------------------------------------
# Boxplot (Island) – Check if body mass varies by location to see if Island can be removed
# ------------------------------------------------------------------------------------------------
sns.boxplot(data=data_cleaned, x='Island', y='Body Mass (g)')
plt.title("Body Mass by Island")
plt.xlabel("Island")
plt.ylabel("Body Mass (g)")
plt.show()

# ------------------------------------------------------------------------------------------------
# Boxplot (Sex) – Check if body mass varies by Sex to see if Sex can be removed
# ------------------------------------------------------------------------------------------------
sns.boxplot(data=data_cleaned, x='Sex', y='Body Mass (g)')
plt.title("Body Mass by Sex")
plt.xlabel("Sex")
plt.ylabel("Body Mass (g)")
plt.show()

# ------------------------------------------------------------------------------------------------
# Pairplot coloured by Body Mass – Useful for exploring how features cluster by target value
# ------------------------------------------------------------------------------------------------
sns.pairplot(data=data_cleaned, hue="Body Mass (g)")
plt.suptitle("Pairplot of All Features by Body Mass", y=1.02)
plt.show()

# ------------------------------------------------------------------------------------------------
# Scatterplots – For all numeric features vs Body Mass (g), excluding Body Mass itself
# ------------------------------------------------------------------------------------------------
numeric_features = data_cleaned.select_dtypes(include='number').columns.drop('Body Mass (g)')

for feature in numeric_features:
    sns.scatterplot(data=data_cleaned, x=feature, y='Body Mass (g)')
    plt.title(f"Body Mass vs {feature}")
    plt.xlabel(feature)
    plt.ylabel("Body Mass (g)")
    plt.grid(True)
    plt.show()
    
# ------------------------------------------------------------------------------------------------
# Correlation Heatmap – Check for correlation with body mass
# ------------------------------------------------------------------------------------------------
sns.heatmap(data_cleaned.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features")
plt.show()

# ------------------------------------------------------------------------------------------------
# Describe Body Mass – Potential target so gather as much information as possible
# ------------------------------------------------------------------------------------------------
data['Body Mass (g)'].describe()

# ================================================================================================
# DATA PREPROCESSING – Preparing data for regression (Body Mass as target)
# ================================================================================================

# Drop non-useful or incomplete columns (found during EDA)
data_preprocessed = data_cleaned.drop(columns=['studyName', 'Sex', 'Island', 'Clutch Completion', 'Delta 15 N (o/oo)', 'Delta 13 C (o/oo)'])

data_preprocessed.shape # Result (444, 4) - 6 features removed

# Fill missing numeric values with mean (since using small dataset)
data_preprocessed = data_preprocessed.fillna(data_preprocessed.mean(numeric_only=True))

# Check final structure before modelling
data_preprocessed.info()
data_preprocessed.head()

# ================================================================================================
# FEATURE SCALING – Normalise numeric features to range [0, 1] using MinMaxScaler
# ================================================================================================

# Input features 
X = data_preprocessed.drop(columns=['Body Mass (g)'])

# Target variable
y = data_preprocessed['Body Mass (g)']

# Scale the input features
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Confirm scaling worked
X_scaled.head()

# ================================================================================================
# HOLDOUT SAMPLES – Save 3 random samples for final prediction demo
# ================================================================================================

# Set a seed for reproducibility
np.random.seed(42)

# Randomly select 3 indices from the full dataset
holdout_indices = np.random.choice(X_scaled.index, size=3, replace=False)

# Extract the holdout samples
X_holdout = X_scaled.loc[holdout_indices]
y_holdout = y.loc[holdout_indices]

# Remove them from the dataset
X_scaled = X_scaled.drop(index=holdout_indices)
y = y.drop(index=holdout_indices)

# ================================================================================================
# MODELLING – Linear Regression vs XGBoost Regressor (with Grid Search)
# ================================================================================================

# Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Check the new shape
X_train.shape # Result: (352, 8)
X_test.shape # Result: (89, 8)

# ------------------------------------------------------------------------------------------------
# Linear Regression – Baseline model
# ------------------------------------------------------------------------------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predict X_test
y_pred_lr = lr_model.predict(X_test)

# ------------------------------------------------------------------------------------------------
# XGBoost Regressor with Grid SearchCV
# ------------------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------------------
# Set Up Grid Search Parameters
# ------------------------------------------------------------------------------------------------

xgb_params_small = {
    'n_estimators': [100, 200], # Number of trees in the model
    'max_depth': [3, 5, 7], # How deep each tree can go
    'learning_rate': [0.05, 0.1], # How fast the model learns
    'subsample': [0.8, 1.0], # How much data to use for each tree
    'colsample_bytree': [0.8, 1.0], # How many features to use for each tree
}

# Results:
# Best XGB Parameters: {'colsample_bytree': 1.0, 'learning_rate': 0.05, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8}
# XGB Test RMSE: 407.28 g
# XGB Test R² Score: 0.85
# Mean CV RMSE: 461.38 +/- 30.43
# Mean CV R²: 0.7565 +/- 0.0520

xgb_params_large = {
    'n_estimators': [100, 200, 300],
    'max_depth': [2, 3, 4, 5],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0, 0.1, 1], # Helps keep the model simple (L1)
    'reg_lambda': [1, 1.5, 2], # Helps prevent overfitting (L2)
    'min_child_weight': [1, 3, 5] # Minimum data needed to split a node
}

# Results:
# Best XGB Parameters: {'colsample_bytree': 1.0, 'learning_rate': 0.01, 'max_depth': 2, 'min_child_weight': 5, 'n_estimators': 300, 'reg_alpha': 0.1, 'reg_lambda': 1, 'subsample': 1.0}
# XGB Test RMSE: 415.77 g
# XGB Test R² Score: 0.84

# ------------------------------------------------------------------------------------------------
# Set Up Grid Search
# ------------------------------------------------------------------------------------------------

xgb_grid = GridSearchCV(
    estimator=XGBRegressor(random_state=42),
    param_grid=xgb_params_small,    # Change params to small or large when required
    cv=5,
    scoring = {
        'rmse': 'neg_root_mean_squared_error',
        'r2': 'r2'
    },
    refit='rmse', 
    verbose=1,
    n_jobs=-1
)

# Fit the grid search with the training data
xgb_grid.fit(X_train, y_train)

# ------------------------------------------------------------------------------------------------
# Evaluate Grid Search Results
# ------------------------------------------------------------------------------------------------

# Retrieve the results
cv_results = xgb_grid.cv_results_

# Get index of best params
best_index = xgb_grid.best_index_

# Extract mean and std for RMSE and R²
mean_rmse = -cv_results['mean_test_rmse'][best_index]
std_rmse = cv_results['std_test_rmse'][best_index]

mean_r2 = cv_results['mean_test_r2'][best_index]
std_r2 = cv_results['std_test_r2'][best_index]

print(f"Mean CV RMSE: {mean_rmse:.2f} +/- {std_rmse:.2f}")
print(f"Mean CV R²: {mean_r2:.4f} +/- {std_r2:.4f}")

# ------------------------------------------------------------------------------------------------
# Set Up Model Using the Best Result From the Grid Search
# ------------------------------------------------------------------------------------------------

# Get the best estimator to be used as the model
best_xgb = xgb_grid.best_estimator_

# Predict X_test
y_pred_xgb = best_xgb.predict(X_test)

print("Best XGB Parameters:", xgb_grid.best_params_)

# ================================================================================================
# EVALUATION – Test Scores, Visualisation, and Feature Interpretation
# ================================================================================================

# ------------------------------------------------------------------------------------------------
# Test Set Performance
# ------------------------------------------------------------------------------------------------
rmse_lr = root_mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

rmse_xgb = root_mean_squared_error(y_test, y_pred_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)

print(f"Linear Regression Test RMSE: {rmse_lr:.2f} g")
print(f"Linear Regression Test R² Score: {r2_lr:.2f}")

print(f"XGB Test RMSE: {rmse_xgb:.2f} g")
print(f"XGB Test R² Score: {r2_xgb:.2f}")

# ------------------------------------------------------------------------------------------------
# Actual vs Predicted Scatter Plots
# ------------------------------------------------------------------------------------------------
plt.scatter(y_test, y_pred_lr, alpha=0.7)
plt.xlabel("Actual Body Mass (g)")
plt.ylabel("Predicted Body Mass (g)")
plt.title("Actual vs Predicted – Linear Regression")
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.grid(True)
plt.show()

plt.scatter(y_test, y_pred_xgb, alpha=0.7)
plt.xlabel("Actual Body Mass (g)")
plt.ylabel("Predicted Body Mass (g)")
plt.title("Actual vs Predicted – XGBoost Regression")
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.grid(True)
plt.show()

# ------------------------------------------------------------------------------------------------
# Bar Chart – Compare RMSE and R² Scores
# ------------------------------------------------------------------------------------------------
models = ['Linear Regression', 'XGBoost']
rmse_values = [rmse_lr, rmse_xgb]
r2_values = [r2_lr, r2_xgb]

plt.figure(figsize=(8, 4))
plt.bar(models, rmse_values, color=['skyblue', 'lightgreen'])
plt.title("RMSE Comparison")
plt.ylabel("Root Mean Squared Error (g)")
plt.ylim(0, max(rmse_values) + 100)
plt.grid(axis='y')
plt.show()

plt.figure(figsize=(8, 4))
plt.bar(models, r2_values, color=['skyblue', 'lightgreen'])
plt.title("R² Score Comparison")
plt.ylabel("R² Score")
plt.ylim(0, 1)
plt.grid(axis='y')
plt.show()

# ------------------------------------------------------------------------------------------------
# XGBoost Feature Importance
# ------------------------------------------------------------------------------------------------
importances = best_xgb.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=importance_df, x='Importance', y='Feature')
plt.title("XGBoost Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

# ================================================================================================
# FINAL DEMO – Predict Body Mass for 3 Unseen Holdout Samples
# ================================================================================================

# Predict body mass for holdout samples
y_holdout_pred = best_xgb.predict(X_holdout)

# Display predicted vs actual values, absolute difference, and percentage error
for i in range(len(y_holdout)):
    actual = y_holdout.iloc[i]
    predicted = y_holdout_pred[i]
    difference = actual - predicted
    percentage_error = abs(difference) / actual * 100
    print(f"Sample {i+1} - Actual: {actual}g, Predicted: {predicted:.2f}g, Difference: {difference:.2f}g, Error: {percentage_error:.2f}%")

# Sample 1 - Actual: 4493g, Predicted: 4815.13g, Difference: -322.13g, Error: 7.17%
# Sample 2 - Actual: 4508g, Predicted: 4479.45g, Difference: 28.55g, Error: 0.63%
# Sample 3 - Actual: 5587g, Predicted: 5634.34g, Difference: -47.34g, Error: 0.85%