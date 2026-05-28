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
    
    # 1. Feature Importances with Waist (Random Forest)
    features_with_waist = ["Bust", "Waist", "Hip", "Height"] + aptitudes
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(df_clean[features_with_waist], y)
    
    importances = pd.Series(rf.feature_importances_, index=features_with_waist)
    print("--- Random Forest Feature Importances ---")
    print(importances.sort_values(ascending=False))
    print()
    
    # 2. 5-Fold CV (With vs Without Waist)
    features_without_waist = ["Bust", "Hip", "Height"] + aptitudes
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"with_waist": [], "no_waist": []},
        "Random Forest": {"with_waist": [], "no_waist": []},
        "Hybrid (Ridge+RF)": {"with_waist": [], "no_waist": []}
    }
    
    for train_idx, val_idx in kf.split(df_clean):
        # Data splits
        X_w_train, X_w_val = df_clean[features_with_waist].iloc[train_idx], df_clean[features_with_waist].iloc[val_idx]
        X_nw_train, X_nw_val = df_clean[features_without_waist].iloc[train_idx], df_clean[features_without_waist].iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Multiple Regression
        mr_w = LinearRegression().fit(X_w_train, y_train)
        results["Multiple Regression"]["with_waist"].append(r2_score(y_val, mr_w.predict(X_w_val)))
        mr_nw = LinearRegression().fit(X_nw_train, y_train)
        results["Multiple Regression"]["no_waist"].append(r2_score(y_val, mr_nw.predict(X_nw_val)))
        
        # Random Forest
        rf_w = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_w_train, y_train)
        results["Random Forest"]["with_waist"].append(r2_score(y_val, rf_w.predict(X_w_val)))
        rf_nw = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_nw_train, y_train)
        results["Random Forest"]["no_waist"].append(r2_score(y_val, rf_nw.predict(X_nw_val)))
        
        # Hybrid
        # With waist
        base_w = Ridge(alpha=1.0).fit(X_w_train[["Bust", "Waist", "Hip", "Height"]], y_train)
        res_w = y_train - base_w.predict(X_w_train[["Bust", "Waist", "Hip", "Height"]])
        corr_w = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X_w_train, res_w)
        pred_w = base_w.predict(X_w_val[["Bust", "Waist", "Hip", "Height"]]) + corr_w.predict(X_w_val)
        results["Hybrid (Ridge+RF)"]["with_waist"].append(r2_score(y_val, pred_w))
        
        # No waist
        base_nw = Ridge(alpha=1.0).fit(X_nw_train[["Bust", "Hip", "Height"]], y_train)
        res_nw = y_train - base_nw.predict(X_nw_train[["Bust", "Hip", "Height"]])
        corr_nw = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X_nw_train, res_nw)
        pred_nw = base_nw.predict(X_nw_val[["Bust", "Hip", "Height"]]) + corr_nw.predict(X_nw_val)
        results["Hybrid (Ridge+RF)"]["no_waist"].append(r2_score(y_val, pred_nw))
        
    print("--- 5-Fold CV: With Waist vs Without Waist ---")
    for name, metrics in results.items():
        w_r2 = np.mean(metrics["with_waist"])
        nw_r2 = np.mean(metrics["no_waist"])
        print(f"{name}: With Waist = {w_r2:.4f} -> No Waist = {nw_r2:.4f} (Change: {nw_r2 - w_r2:+.4f})")

if __name__ == "__main__":
    main()
