
# CodeAlpha Task 4
# Sales Prediction using Python

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Dataset
df = pd.read_csv("Advertising.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# 2. Data Cleaning
df.columns = df.columns.str.strip()

# Remove unnecessary index column if present
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

print("\nMissing Values:")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

print("\nDataset Shape:", df.shape)
print("\nStatistical Summary:")
print(df.describe())

# 3. Define Features and Target
features = ["TV", "Radio", "Newspaper"]
target = "Sales"

X = df[features]
y = df[target]

# 4. Exploratory Data Analysis
os.makedirs("outputs", exist_ok=True)

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Advertising and Sales Correlation")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

# Advertising vs Sales
for column in features:
    plt.figure(figsize=(7, 5))
    sns.regplot(data=df, x=column, y="Sales")
    plt.title(f"{column} Advertising vs Sales")
    plt.tight_layout()
    plt.savefig(f"outputs/{column.lower()}_vs_sales.png")
    plt.show()

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Linear Regression Model
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

# 7. Random Forest Model
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

# 8. Model Evaluation
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    print(f"\n{name} Results")
    print("MAE:", round(mae, 3))
    print("MSE:", round(mse, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 4))

    return r2

lr_score = evaluate_model(
    "Linear Regression", y_test, lr_predictions
)

rf_score = evaluate_model(
    "Random Forest", y_test, rf_predictions
)

# 9. Actual vs Predicted Sales
best_predictions = (
    lr_predictions if lr_score >= rf_score else rf_predictions
)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_predictions)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png")
plt.show()

# 10. Feature Importance
plt.figure(figsize=(8, 5))

if rf_score >= lr_score:
    importance = pd.Series(
        rf_model.feature_importances_,
        index=features
    )
    importance_title = "Random Forest Feature Importance"
else:
    importance = pd.Series(
        np.abs(lr_model.coef_),
        index=features
    )
    importance_title = "Absolute Linear Regression Coefficients"

importance = importance.sort_values(ascending=False)

sns.barplot(x=importance.values, y=importance.index)
plt.title(importance_title)
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/advertising_feature_importance.png")
plt.show()

print("\nAdvertising Channel Analysis:")
print(importance)

# 11. Predict Sales for New Advertising Budget
new_budget = pd.DataFrame({
    "TV": [200],
    "Radio": [30],
    "Newspaper": [20]
})

best_model = (
    lr_model if lr_score >= rf_score else rf_model
)

predicted_sales = best_model.predict(new_budget)

print("\nNew Advertising Budget:")
print(new_budget)

print(
    "Predicted Sales:",
    round(predicted_sales[0], 2)
)

# 12. Final Summary
print("\n========== PROJECT SUMMARY ==========")
print("Total Records:", len(df))
print("Best Model:", "Linear Regression" if lr_score >= rf_score else "Random Forest")
print("Linear Regression R2:", round(lr_score, 4))
print("Random Forest R2:", round(rf_score, 4))
print("All graphs saved in outputs folder.")

print("\nCodeAlpha Task 4 Completed Successfully!")
