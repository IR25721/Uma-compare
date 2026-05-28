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
    
    # Store raw Turf before mapping for the binary feature
    df_clean["Is_Turf_A"] = (df_clean["Turf"] == "A").astype(int)
    
    # Map aptitudes to ordinal numeric
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    y = df_clean["Mean-Weight"]
    
    # Feature sets
    # Base: Hip, Height, and ordinal aptitudes (1-7 scale)
    features_base = ["Hip", "Height"] + aptitudes
    
    # Modified: Replace ordinal Turf with binary Is_Turf_A
    features_binary_turf = ["Hip", "Height", "Is_Turf_A", "Dirt", "Short", "Mile", "Middle", "Long"]
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"Base": [], "Binary_Turf": []},
        "Random Forest": {"Base": [], "Binary_Turf": []},
        "Hybrid (Ridge+RF)": {"Base": [], "Binary_Turf": []}
    }
    
    for train_idx, val_idx in kf.split(df_clean):
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Data splits
        X_b_train, X_b_val = df_clean[features_base].iloc[train_idx], df_clean[features_base].iloc[val_idx]
        X_m_train, X_m_val = df_clean[features_binary_turf].iloc[train_idx], df_clean[features_binary_turf].iloc[val_idx]
        
        # Multiple Regression
        mr_b = LinearRegression().fit(X_b_train, y_train)
        results["Multiple Regression"]["Base"].append(r2_score(y_val, mr_b.predict(X_b_val)))
        mr_m = LinearRegression().fit(X_m_train, y_train)
        results["Multiple Regression"]["Binary_Turf"].append(r2_score(y_val, mr_m.predict(X_m_val)))
        
        # Random Forest
        rf_b = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_b_train, y_train)
        results["Random Forest"]["Base"].append(r2_score(y_val, rf_b.predict(X_b_val)))
        rf_m = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_m_train, y_train)
        results["Random Forest"]["Binary_Turf"].append(r2_score(y_val, rf_m.predict(X_m_val)))
        
        # Hybrid
        base_mod_b = Ridge(alpha=1.0).fit(X_b_train[["Hip", "Height"]], y_train)
        res_b = y_train - base_mod_b.predict(X_b_train[["Hip", "Height"]])
        corr_b = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X_b_train, res_b)
        pred_b = base_mod_b.predict(X_b_val[["Hip", "Height"]]) + corr_b.predict(X_b_val)
        results["Hybrid (Ridge+RF)"]["Base"].append(r2_score(y_val, pred_b))
        
        base_mod_m = Ridge(alpha=1.0).fit(X_m_train[["Hip", "Height"]], y_train)
        res_m = y_train - base_mod_m.predict(X_m_train[["Hip", "Height"]])
        corr_m = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X_m_train, res_m)
        pred_m = base_mod_m.predict(X_m_val[["Hip", "Height"]]) + corr_m.predict(X_m_val)
        results["Hybrid (Ridge+RF)"]["Binary_Turf"].append(r2_score(y_val, pred_m))
            
    print("--- 5-Fold CV: Ordinal Turf vs Binary Turf (Is A?) ---")
    for model_name, metrics in results.items():
        r2_base = np.mean(metrics["Base"])
        r2_mod = np.mean(metrics["Binary_Turf"])
        print(f"[{model_name}]")
        print(f"  Base (Ordinal Turf) : {r2_base:.4f}")
        print(f"  Binary Turf (A=1)   : {r2_mod:.4f} (Change: {r2_mod - r2_base:+.4f})\n")

if __name__ == "__main__":
    main()
