import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score

# Load Data
data = pd.read_csv("data.csv")

# Convert Invoice Date to datetime
data["Invoice Date"] = pd.to_datetime(data["Invoice Date"])

# Convert relevant columns to numeric
cols_to_convert = ["Price per Unit", "Units Sold", "Total Sales", "Operating Profit", "Operating Margin"]
for col in cols_to_convert:
    data[col] = data[col].replace(",", "", regex=True).astype(float)

# EDA - Visualizations
plt.figure(figsize=(10, 6))
sns.heatmap(data[cols_to_convert].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Feature Engineering
data["Profit Margin"] = data["Operating Profit"] / data["Total Sales"]
data.fillna(0, inplace=True)  # Handle division by zero cases

# Define Features & Target
X = data.drop(columns=["Operating Profit", "Invoice Date", "Retailer ID"])
y = data["Operating Profit"]

# Train-Test Split (60-40)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

# Apply Regularization
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred_ridge = ridge.predict(X_test)

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred_ridge)
mse = mean_squared_error(y_test, y_pred_ridge)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_ridge)

# Print Evaluation Metrics
print(f"MAE: {mae}")
print(f"MSE: {mse}")
print(f"RMSE: {rmse}")
print(f"R2 Score: {r2}")
