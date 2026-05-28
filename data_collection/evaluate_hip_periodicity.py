import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
    
    # Base Features (Waist removed based on previous findings)
    features_base = ["Bust", "Hip", "Height"] + aptitudes
    
    # 1. Create Periodicity Features for Hip
    # Modulo 5: Captures the 5cm cycle
    df_clean["Hip_mod5"] = df_clean["Hip"] % 5
    
    # Distance to nearest 5: 0, 1, 2
    df_clean["Hip_dist5"] = np.minimum(df_clean["Hip_mod5"], 5 - df_clean["Hip_mod5"])
    
    # Magic Number: The huge spikes at 80, 85, 88
    df_clean["Hip_is_magic"] = df_clean["Hip"].isin([80, 85, 88]).astype(int)
    
    features_periodic = features_base + ["Hip_dist5", "Hip_is_magic"]
    
    # 2. 5-Fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"base": [], "periodic": []},
        "Random Forest": {"base": [], "periodic": []},
        "Hybrid (Ridge+RF)": {"base": [], "periodic": []}
    }
    
    for train_idx, val_idx in kf.split(df_clean):
        # Data splits
        X_b_train, X_b_val = df_clean[features_base].iloc[train_idx], df_clean[features_base].iloc[val_idx]
        X_p_train, X_p_val = df_clean[features_periodic].iloc[train_idx], df_clean[features_periodic].iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Multiple Regression
        mr_b = LinearRegression().fit(X_b_train, y_train)
        results["Multiple Regression"]["base"].append(r2_score(y_val, mr_b.predict(X_b_val)))
        mr_p = LinearRegression().fit(X_p_train, y_train)
        results["Multiple Regression"]["periodic"].append(r2_score(y_val, mr_p.predict(X_p_val)))
        
        # Random Forest
        rf_b = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_b_train, y_train)
        results["Random Forest"]["base"].append(r2_score(y_val, rf_b.predict(X_b_val)))
        rf_p = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_p_train, y_train)
        results["Random Forest"]["periodic"].append(r2_score(y_val, rf_p.predict(X_p_val)))
        
        # Hybrid
        # Base
        base_mod_b = Ridge(alpha=1.0).fit(X_b_train[["Bust", "Hip", "Height"]], y_train)
        res_b = y_train - base_mod_b.predict(X_b_train[["Bust", "Hip", "Height"]])
        corr_b = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X_b_train, res_b)
        pred_b = base_mod_b.predict(X_b_val[["Bust", "Hip", "Height"]]) + corr_b.predict(X_b_val)
        results["Hybrid (Ridge+RF)"]["base"].append(r2_score(y_val, pred_b))
        
        # Periodic
        phys_p = ["Bust", "Hip", "Height", "Hip_dist5", "Hip_is_magic"]
        base_mod_p = Ridge(alpha=1.0).fit(X_p_train[phys_p], y_train)
        res_p = y_train - base_mod_p.predict(X_p_train[phys_p])
        corr_p = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X_p_train, res_p)
        pred_p = base_mod_p.predict(X_p_val[phys_p]) + corr_p.predict(X_p_val)
        results["Hybrid (Ridge+RF)"]["periodic"].append(r2_score(y_val, pred_p))
        
    print("--- 5-Fold CV: Baseline (No Waist) vs Hip Periodicity Added ---")
    for name, metrics in results.items():
        b_r2 = np.mean(metrics["base"])
        p_r2 = np.mean(metrics["periodic"])
        print(f"{name}: Base = {b_r2:.4f} -> Periodic = {p_r2:.4f} (Change: {p_r2 - b_r2:+.4f})")
        
    # Let's also print Feature Importance for RF Periodic to see how it uses them
    rf_full = RandomForestRegressor(n_estimators=100, random_state=42).fit(df_clean[features_periodic], y)
    importances = pd.Series(rf_full.feature_importances_, index=features_periodic).sort_values(ascending=False)
    print("\n--- RF Feature Importances (Periodic Model) ---")
    print(importances)

if __name__ == "__main__":
    main()
