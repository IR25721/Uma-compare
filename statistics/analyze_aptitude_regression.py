
import pandas as pd
import numpy as np
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")

def analyze_regression():
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return

    # Load data
    df = pd.read_csv(input_csv)
    
    # 1. Remove BaseName as requested
    if "BaseName" in df.columns:
        df = df.drop(columns=["BaseName"])
        print("Dropped 'BaseName' column.")
    
    # 2. Encode Aptitudes (Ordinal Scale)
    # S=8, A=7, B=6, C=5, D=4, E=3, F=2, G=1
    aptitude_map = {
        "S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1
    }
    
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    
    # Apply mapping
    for apt in aptitudes:
        df[apt] = df[apt].map(aptitude_map)
        
    # 3. Select Features and Target
    # Features: Body Metrics + Aptitudes
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    features = body_metrics + aptitudes
    target = "Mean-Weight"
    
    # 4. Drop rows with missing values
    df_clean = df.dropna(subset=features + [target])
    
    print(f"Data points used: {len(df_clean)}")
    
    # 5. Prepare X and y
    X = df_clean[features].values
    y = df_clean[target].values
    
    # Add intercept column
    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    
    # 6. Run Regression (Least Squares)
    # theta = (X^T X)^-1 X^T y
    theta, residuals, rank, s = np.linalg.lstsq(X_with_intercept, y, rcond=None)
    
    intercept = theta[0]
    coefficients = theta[1:]
    
    # 7. Calculate R-squared
    y_mean = np.mean(y)
    ss_total = np.sum((y - y_mean) ** 2)
    ss_res = np.sum((y - (X_with_intercept @ theta)) ** 2)
    r_squared = 1 - (ss_res / ss_total)
    
    # Output Results
    print("\n--- Multiple Regression Analysis Results ---")
    print(f"Target: {target}")
    print(f"R-squared: {r_squared:.4f}")
    
    print("\n--- Coefficients ---")
    print(f"Intercept: {intercept:.4f}")
    
    # Display coefficients sorted by absolute value impact? Or just list them.
    # Group by category
    print("\n[Body Metrics]")
    for i, feat in enumerate(body_metrics):
        print(f"{feat}: {coefficients[i]:.4f}")
        
    print("\n[Aptitudes (S=8 ... G=1)]")
    for i, feat in enumerate(aptitudes):
        # Index in coefficients array is offset by len(body_metrics)
        idx = len(body_metrics) + i
        print(f"{feat}: {coefficients[idx]:.4f}")
        
    # Interpretation
    print("\n--- Regression Equation ---")
    equation_parts = []
    
    # helper for sign
    def fmt_coef(c, name):
        sign = "+" if c >= 0 else "-"
        return f"{sign} {abs(c):.2f}({name})"

    # Body
    for i, feat in enumerate(body_metrics):
        equation_parts.append(fmt_coef(coefficients[i], feat))
        
    # Aptitude
    for i, feat in enumerate(aptitudes):
        idx = len(body_metrics) + i
        equation_parts.append(fmt_coef(coefficients[idx], feat))
        
    equation = f"Weight = {intercept:.2f} " + " ".join(equation_parts)
    print(equation)

    print("\n--- Interpretation ---")
    print("Positive coefficient means higher value -> heavier weight.")
    print("Negative coefficient means higher value -> lighter weight.")

    # 8. Prediction and Analysis
    df_clean["Predicted-Weight"] = X_with_intercept @ theta
    df_clean["Diff"] = df_clean["Predicted-Weight"] - df_clean[target]
    
    # Save predictions
    output_pred_csv = os.path.join(base_dir, "data", "uma_weight_prediction.csv")
    df_clean.to_csv(output_pred_csv, index=False)
    print(f"\nPredictions saved to {output_pred_csv}")
    
    # Show Top 5 Heavier than Predicted (Negative Diff in my calculation was Pred - Actual... wait)
    # If Pred > Actual, it's "Predicted to be heavier", checking my math:
    # Diff = Pred - Actual. 
    # If Diff is Positive: Pred=500, Actual=450 -> Diff=+50. Result: Real horse is LIGHTER than model expects.
    # If Diff is Negative: Pred=450, Actual=500 -> Diff=-50. Result: Real horse is HEAVIER than model expects.
    
    print("\n--- Top 5 Heavier than Predicted (Real > Pred) ---")
    # Sort by Diff ascending (most negative first)
    heavier_than_pred = df_clean.sort_values("Diff").head(5)
    for _, row in heavier_than_pred.iterrows():
        print(f"{row['Name']}: Real {row[target]:.1f}kg vs Pred {row['Predicted-Weight']:.1f}kg (Diff: {row['Diff']:.1f}kg)")

    print("\n--- Top 5 Lighter than Predicted (Real < Pred) ---")
    # Sort by Diff descending (most positive first)
    lighter_than_pred = df_clean.sort_values("Diff", ascending=False).head(5)
    for _, row in lighter_than_pred.iterrows():
         print(f"{row['Name']}: Real {row[target]:.1f}kg vs Pred {row['Predicted-Weight']:.1f}kg (Diff: {row['Diff']:.1f}kg)")

    print("\n--- Top 5 Best Fits (Smallest Absolute Diff) ---")
    df_clean["AbsDiff"] = df_clean["Diff"].abs()
    best_fits = df_clean.sort_values("AbsDiff").head(5)
    for _, row in best_fits.iterrows():
        print(f"{row['Name']}: Real {row[target]:.1f}kg vs Pred {row['Predicted-Weight']:.1f}kg (Diff: {row['Diff']:.1f}kg)")

    # Standard Deviation of Residuals
    std_dev_resid = df_clean["Diff"].std()
    rmse = np.sqrt(np.mean(df_clean["Diff"]**2))
    print(f"\n--- Residual Analysis ---")
    print(f"Standard Deviation of Residuals: {std_dev_resid:.4f} kg")
    print(f"RMSE (Root Mean Squared Error): {rmse:.4f} kg")

if __name__ == "__main__":
    analyze_regression()
