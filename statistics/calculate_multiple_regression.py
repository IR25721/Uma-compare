

import pandas as pd
import numpy as np
import os

# Load data
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
csv_path = os.path.join(base_dir, "data", "uma_full_body_metrics.csv")
df = pd.read_csv(csv_path)

# Prepare data
target = "Mean-Weight"
features = ["Bust", "Waist", "Hip", "Height"]

# Drop rows with missing values
df_clean = df.dropna(subset=features + [target])

X = df_clean[features].values
y = df_clean[target].values

# Add intercept term (column of 1s)
X_with_intercept = np.column_stack([np.ones(len(X)), X])

# Fit model using Least Squares
# theta = (X^T X)^-1 X^T y
# or use lstsq
theta, residuals, rank, s = np.linalg.lstsq(X_with_intercept, y, rcond=None)

intercept = theta[0]
coefficients = theta[1:]

# Get Reference data (e.g., Special Week)
ref_name = "スペシャルウィーク"
ref_row = df_clean[df_clean["Name"] == ref_name]

if ref_row.empty:
    # Fallback to first row
    ref_row = df_clean.iloc[[0]]
    ref_name = ref_row["Name"].values[0]

# Predict for reference
ref_metrics = ref_row[features].values[0]
predicted_weight = intercept + np.dot(ref_metrics, coefficients)
actual_weight = ref_row[target].values[0]

# Output Results
print("--- Multiple Regression Analysis Results (NumPy) ---")
print(f"Target Variable: {target}")
print(f"Features: {', '.join(features)}")
print(f"Data points used: {len(df_clean)}")

print("\n--- Regression Equation ---")
equation_parts = [f"{coef:.2f} * {feat}" for coef, feat in zip(coefficients, features)]
equation = f"{target} = {intercept:.2f} + " + " + ".join(equation_parts)
print(equation)

print("\n--- Coefficients ---")
print(f"Intercept: {intercept:.4f}")
for feat, coef in zip(features, coefficients):
    print(f"{feat}: {coef:.4f}")

print(f"\n--- Example Calculation ({ref_name}) ---")
print("Input Values:")
for feat, val in zip(features, ref_metrics):
    print(f"  {feat}: {val}")

print(f"\nCalculated: {predicted_weight:.2f} kg")
print(f"Actual: {actual_weight:.2f} kg")
print(f"Difference: {predicted_weight - actual_weight:.2f} kg")
