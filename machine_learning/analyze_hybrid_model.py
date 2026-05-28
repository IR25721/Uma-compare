
import pandas as pd
import numpy as np
import os
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")

def analyze_hybrid_model():
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return

    # Load data
    df = pd.read_csv(input_csv)
    
    # Remove BaseName
    if "BaseName" in df.columns:
        df = df.drop(columns=["BaseName"])
    
    # Encode Aptitudes
    aptitude_map = {
        "S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1
    }
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    for apt in aptitudes:
        df[apt] = df[apt].map(aptitude_map)

    # Features
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    target = "Mean-Weight"
    features = body_metrics + aptitudes
    
    # Clean Data
    df_clean = df.dropna(subset=features + [target]).copy()
    print(f"Data points: {len(df_clean)}")

    # Stage 1: Base Model (Ridge Regression on Physical Metrics)
    X_phys = df_clean[body_metrics]
    y = df_clean[target]
    
    model_base = Ridge(alpha=1.0)
    model_base.fit(X_phys, y)
    pred_base = model_base.predict(X_phys)
    
    # Residuals
    residuals = y - pred_base
    
    # Stage 2: Correction Model (Random Forest on All Features)
    # Why full features? To capture non-linearities in physical metrics AND aptitude effects
    X_all = df_clean[features]
    
    model_correction = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
    model_correction.fit(X_all, residuals)
    pred_correction = model_correction.predict(X_all)
    
    # Final Prediction
    final_pred = pred_base + pred_correction
    
    # Evaluation
    r2 = r2_score(y, final_pred)
    rmse = np.sqrt(mean_squared_error(y, final_pred))
    
    print("\n--- Hybrid Model (Tachyon Plan) Results ---")
    print(f"R-squared: {r2:.4f}")
    print(f"RMSE: {rmse:.4f} kg")
    
    # Analysis of "Correction"
    df_result = df_clean.copy()
    df_result["Base_Pred"] = pred_base
    df_result["Correction"] = pred_correction
    df_result["Final_Pred"] = final_pred
    df_result["Diff"] = final_pred - y # Overall Error
    
    print("\n--- Correction Logic Analysis: Top 5 Positive Corrections (Muscle/Dense/Heavy) ---")
    # Large Positive Correction = Adding weight to base estimate
    positive_corr = df_result.sort_values("Correction", ascending=False).head(5)
    for _, row in positive_corr.iterrows():
        print(f"{row['Name']}: Base {row['Base_Pred']:.1f} + Corr {row['Correction']:.1f} = Final {row['Final_Pred']:.1f} (Real: {row[target]:.1f})")

    print("\n--- Correction Logic Analysis: Top 5 Negative Corrections (Light/Air/Fairy) ---")
    # Large Negative Correction = Removing weight from base estimate
    negative_corr = df_result.sort_values("Correction", ascending=True).head(5)
    for _, row in negative_corr.iterrows():
        print(f"{row['Name']}: Base {row['Base_Pred']:.1f} + Corr {row['Correction']:.1f} = Final {row['Final_Pred']:.1f} (Real: {row[target]:.1f})")

    # Specific check for Haru Urara
    urara = df_result[df_result['Name'].str.contains("ハルウララ")]
    if not urara.empty:
        u_row = urara.iloc[0]
        print(f"\n--- Haru Urara Analysis ---")
        print(f"Name: {u_row['Name']}")
        print(f"Physical Base: {u_row['Base_Pred']:.1f} kg")
        print(f"Correction: {u_row['Correction']:.1f} kg")
        print(f"Final Pred: {u_row['Final_Pred']:.1f} kg (Real: {u_row[target]:.1f})")

if __name__ == "__main__":
    analyze_hybrid_model()
