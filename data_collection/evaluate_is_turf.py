import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    df = pd.read_csv(input_csv)
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    
    # Map aptitudes
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    # Create IsTurf variable (1 if Turf >= Dirt, 0 otherwise)
    df_clean["IsTurf"] = (df_clean["Turf"] >= df_clean["Dirt"]).astype(int)
    
    y = df_clean["Mean-Weight"]
    
    # Feature sets (Hip, Height are base physical traits)
    features_base = ["Hip", "Height", "Turf", "Dirt", "Short", "Mile", "Middle", "Long"]
    
    # Replace Turf and Dirt with the single IsTurf feature
    features_is_turf = ["Hip", "Height", "IsTurf", "Short", "Mile", "Middle", "Long"]
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"Base": [], "IsTurf": []},
        "Random Forest": {"Base": [], "IsTurf": []}
    }
    
    for train_idx, val_idx in kf.split(df_clean):
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Data splits
        X_b_train, X_b_val = df_clean[features_base].iloc[train_idx], df_clean[features_base].iloc[val_idx]
        X_m_train, X_m_val = df_clean[features_is_turf].iloc[train_idx], df_clean[features_is_turf].iloc[val_idx]
        
        # Multiple Regression
        mr_b = LinearRegression().fit(X_b_train, y_train)
        results["Multiple Regression"]["Base"].append(r2_score(y_val, mr_b.predict(X_b_val)))
        mr_m = LinearRegression().fit(X_m_train, y_train)
        results["Multiple Regression"]["IsTurf"].append(r2_score(y_val, mr_m.predict(X_m_val)))
        
        # Random Forest
        rf_b = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_b_train, y_train)
        results["Random Forest"]["Base"].append(r2_score(y_val, rf_b.predict(X_b_val)))
        rf_m = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_m_train, y_train)
        results["Random Forest"]["IsTurf"].append(r2_score(y_val, rf_m.predict(X_m_val)))
            
    print("--- 5-Fold CV: Separate Turf/Dirt vs Unified IsTurf ---")
    for model_name, metrics in results.items():
        r2_base = np.mean(metrics["Base"])
        r2_mod = np.mean(metrics["IsTurf"])
        print(f"[{model_name}]")
        print(f"  Base (Turf & Dirt separate) : {r2_base:.4f}")
        print(f"  Unified (IsTurf only)       : {r2_mod:.4f} (Change: {r2_mod - r2_base:+.4f})\n")

if __name__ == "__main__":
    main()
