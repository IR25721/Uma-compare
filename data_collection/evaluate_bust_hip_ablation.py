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
        
    y = df_clean["Mean-Weight"]
    
    # Define Feature Sets (Waist is already permanently removed based on previous findings)
    features_both = ["Bust", "Hip", "Height"] + aptitudes
    features_no_bust = ["Hip", "Height"] + aptitudes
    features_no_hip = ["Bust", "Height"] + aptitudes
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"Both": [], "No_Bust": [], "No_Hip": []},
        "Random Forest": {"Both": [], "No_Bust": [], "No_Hip": []},
        "Hybrid (Ridge+RF)": {"Both": [], "No_Bust": [], "No_Hip": []}
    }
    
    for train_idx, val_idx in kf.split(df_clean):
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        for name, feats in [("Both", features_both), ("No_Bust", features_no_bust), ("No_Hip", features_no_hip)]:
            X_train, X_val = df_clean[feats].iloc[train_idx], df_clean[feats].iloc[val_idx]
            
            # Multiple Regression
            mr = LinearRegression().fit(X_train, y_train)
            results["Multiple Regression"][name].append(r2_score(y_val, mr.predict(X_val)))
            
            # Random Forest
            rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
            results["Random Forest"][name].append(r2_score(y_val, rf.predict(X_val)))
            
            # Hybrid
            # The physical columns are the ones that are NOT aptitudes
            phys_cols = [c for c in feats if c not in aptitudes]
            base_mod = Ridge(alpha=1.0).fit(X_train[phys_cols], y_train)
            res = y_train - base_mod.predict(X_train[phys_cols])
            corr_mod = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X_train, res)
            pred = base_mod.predict(X_val[phys_cols]) + corr_mod.predict(X_val)
            results["Hybrid (Ridge+RF)"][name].append(r2_score(y_val, pred))
            
    print("--- 5-Fold CV: Ablation Study (Bust vs Hip) ---")
    for model_name, metrics in results.items():
        r2_both = np.mean(metrics["Both"])
        r2_no_bust = np.mean(metrics["No_Bust"])
        r2_no_hip = np.mean(metrics["No_Hip"])
        print(f"\n[{model_name}]")
        print(f"  1. Both (Bust & Hip) : {r2_both:.4f}")
        print(f"  2. Remove Bust       : {r2_no_bust:.4f} (Change from Both: {r2_no_bust - r2_both:+.4f})")
        print(f"  3. Remove Hip        : {r2_no_hip:.4f} (Change from Both: {r2_no_hip - r2_both:+.4f})")

if __name__ == "__main__":
    main()
