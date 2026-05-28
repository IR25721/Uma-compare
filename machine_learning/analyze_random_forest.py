
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
output_plot = os.path.join(base_dir, "plots", "feature_importance.png")

def analyze_random_forest():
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

    # Features and Target
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    target = "Mean-Weight"
    features = body_metrics + aptitudes
    
    # Drop missing values
    df_clean = df.dropna(subset=features + [target]).copy()
    print(f"Data points used: {len(df_clean)}")
    
    X = df_clean[features].values
    y = df_clean[target].values
    
    # Random Forest Model
    # Using 100 trees, fixed random_state for reproducibility
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # Prediction
    y_pred = rf.predict(X)
    
    # Metrics
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    print("\n--- Random Forest Analysis Results (Plan B) ---")
    print(f"Target: {target}")
    print(f"R-squared: {r2:.4f}")
    print(f"RMSE: {rmse:.4f} kg")
    
    # Feature Importance
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n--- Feature Importance ---")
    for f in range(X.shape[1]):
        print(f"{features[indices[f]]}: {importances[indices[f]]:.4f}")
        
    # Plot Feature Importance
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importance (Random Forest)")
    plt.barh(range(X.shape[1]), importances[indices], align="center")
    plt.yticks(range(X.shape[1]), [features[i] for i in indices])
    plt.xlabel("Relative Importance")
    plt.tight_layout()
    plt.savefig(output_plot)
    print(f"\nFeature importance plot saved to {output_plot}")

    # Outlier Analysis using RF predictions
    df_clean["Predicted-Weight-RF"] = y_pred
    df_clean["Diff-RF"] = df_clean["Predicted-Weight-RF"] - df_clean[target]
    
    print("\n--- Top 5 Lighter than Predicted (RF) - Real < Pred ---")
    lighter = df_clean.sort_values("Diff-RF", ascending=False).head(5)
    for _, row in lighter.iterrows():
        print(f"{row['Name']}: Real {row[target]:.1f} vs Pred {row['Predicted-Weight-RF']:.1f} (Diff: {row['Diff-RF']:.1f})")

    print("\n--- Top 5 Heavier than Predicted (RF) - Real > Pred ---")
    heavier = df_clean.sort_values("Diff-RF").head(5)
    for _, row in heavier.iterrows():
        print(f"{row['Name']}: Real {row[target]:.1f} vs Pred {row['Predicted-Weight-RF']:.1f} (Diff: {row['Diff-RF']:.1f})")

    print("\n--- Top 5 Best Fits (Smallest Absolute Diff) ---")
    df_clean["AbsDiff-RF"] = df_clean["Diff-RF"].abs()
    best_fits = df_clean.sort_values("AbsDiff-RF").head(5)
    for _, row in best_fits.iterrows():
        print(f"{row['Name']}: Real {row[target]:.1f} vs Pred {row['Predicted-Weight-RF']:.1f} (Diff: {row['Diff-RF']:.1f})")
    
    # Max/Min summary
    max_diff_row = df_clean.loc[df_clean["Diff-RF"].idxmax()]
    min_diff_row = df_clean.loc[df_clean["Diff-RF"].idxmin()]
    min_abs_row = df_clean.loc[df_clean["AbsDiff-RF"].idxmin()]
    
    print("\n--- Summary of Extremes ---")
    print(f"Max Deviation (Lighter than Pred): {max_diff_row['Name']} ({max_diff_row['Diff-RF']:.1f} kg)")
    print(f"Max Deviation (Heavier than Pred): {min_diff_row['Name']} ({min_diff_row['Diff-RF']:.1f} kg)")
    print(f"Best Fit (Closest): {min_abs_row['Name']} ({min_abs_row['Diff-RF']:.1f} kg)")

if __name__ == "__main__":
    analyze_random_forest()
