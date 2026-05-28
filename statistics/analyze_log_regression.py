
import pandas as pd
import numpy as np
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")

def analyze_log_regression():
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return

    # Load data
    df = pd.read_csv(input_csv)
    
    # Remove BaseName if present
    if "BaseName" in df.columns:
        df = df.drop(columns=["BaseName"])
    
    # Encode Aptitudes (S=8...G=1)
    aptitude_map = {
        "S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1
    }
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    for apt in aptitudes:
        df[apt] = df[apt].map(aptitude_map)

    # Physical Metrics to Log Transform
    # We want to model: Weight = k * Height^a * Waist^b ...
    # So log(Weight) = log(k) + a*log(Height) + b*log(Waist) ...
    
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    target = "Mean-Weight"
    
    # Drop missing values
    features_all = body_metrics + aptitudes
    df_clean = df.dropna(subset=features_all + [target]).copy()
    
    print(f"Data points used: {len(df_clean)}")
    
    # Log Transform Physical Metrics & Target
    # Aptitudes are kept linear in the log-model (acting as multipliers in original scale)
    # log(W) = ... + coeff * Aptitude
    # => W = ... * exp(coeff * Aptitude)
    # This means increasing Aptitude by 1 rank multiplies Weight by exp(coeff).
    
    for col in body_metrics + [target]:
        df_clean[f"log_{col}"] = np.log(df_clean[col])
        
    # Prepare X and y
    # X includes log_Height, log_Waist..., and linear Aptitudes
    X_cols = [f"log_{c}" for c in body_metrics] + aptitudes
    y_col = f"log_{target}"
    
    X = df_clean[X_cols].values
    y = df_clean[y_col].values
    
    # Add Intercept
    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    
    # Run OLS
    theta, residuals, rank, s = np.linalg.lstsq(X_with_intercept, y, rcond=None)
    
    intercept = theta[0]
    coefficients = theta[1:]
    
    # Calculate R-squared
    y_mean = np.mean(y)
    ss_total = np.sum((y - y_mean) ** 2)
    ss_res = np.sum((y - (X_with_intercept @ theta)) ** 2)
    r_squared = 1 - (ss_res / ss_total)
    
    print("\n--- Log-Log Regression Results (Plan A) ---")
    print(f"Target: log({target})")
    print(f"R-squared: {r_squared:.4f}")
    
    print("\n--- Coefficients (Elasticity / Multipliers) ---")
    print(f"Intercept (log k): {intercept:.4f} -> k = {np.exp(intercept):.4f}")
    
    print("\n[Physical Metrics (Elasticity)]")
    # coeff = % change in Weight for 1% change in Metric (approx)
    for i, col in enumerate(body_metrics):
        print(f"{col}: {coefficients[i]:.4f}")
        
    print("\n[Aptitudes (Multiplier effect)]")
    # these are typically small values. exp(coeff) is the multiplier for 1 rank increase.
    for i, col in enumerate(aptitudes):
        idx = len(body_metrics) + i
        coef = coefficients[idx]
        multiplier = np.exp(coef)
        print(f"{col}: {coef:.4f} (x{multiplier:.4f} per rank)")

    # Prediction & Residuals (Back to linear scale)
    log_pred = X_with_intercept @ theta
    df_clean["Predicted-Weight"] = np.exp(log_pred)
    df_clean["Diff"] = df_clean["Predicted-Weight"] - df_clean[target]
    
    # Stats
    rmse = np.sqrt(np.mean(df_clean["Diff"]**2))
    print(f"\nRMSE (Linear Scale): {rmse:.4f} kg")
    
    # Top Outliers
    print("\n--- Top 5 Lighter than Predicted ---")
    lighter = df_clean.sort_values("Diff", ascending=False).head(5)
    for _, row in lighter.iterrows():
        print(f"{row['Name']}: Real {row[target]:.1f} vs Pred {row['Predicted-Weight']:.1f} (Diff: {row['Diff']:.1f})")
        
    print("\n--- Top 5 Heavier than Predicted ---")
    heavier = df_clean.sort_values("Diff").head(5)
    for _, row in heavier.iterrows():
        print(f"{row['Name']}: Real {row[target]:.1f} vs Pred {row['Predicted-Weight']:.1f} (Diff: {row['Diff']:.1f})")

if __name__ == "__main__":
    analyze_log_regression()
