import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    
    # ユーザー指示により、WaistとHipを削除（BustとHeightのみ使用）
    body_metrics = ["Bust", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    
    # 欠損値処理
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    df_transformed = df_clean.copy()
    
    # 1. Standardize the remaining physical features
    scaler_std = StandardScaler()
    std_features = [f"{m}_std" for m in body_metrics]
    df_transformed[std_features] = scaler_std.fit_transform(df_transformed[body_metrics])
    
    # 2. Min-Max scale the remaining physical features
    scaler_mm = MinMaxScaler()
    mm_features = [f"{m}_mm" for m in body_metrics]
    df_transformed[mm_features] = scaler_mm.fit_transform(df_transformed[body_metrics])
    
    features_base = body_metrics + aptitudes
    features_std = std_features + aptitudes
    features_mm = mm_features + aptitudes
    
    y = df_clean["Mean-Weight"]
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"base_r2": [], "std_r2": [], "mm_r2": [], "base_rmse": [], "std_rmse": [], "mm_rmse": []},
        "Random Forest": {"base_r2": [], "std_r2": [], "mm_r2": [], "base_rmse": [], "std_rmse": [], "mm_rmse": []},
        "Hybrid Model": {"base_r2": [], "std_r2": [], "mm_r2": [], "base_rmse": [], "std_rmse": [], "mm_rmse": []}
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(df_transformed)):
        X_train_b, X_val_b = df_transformed[features_base].iloc[train_idx], df_transformed[features_base].iloc[val_idx]
        X_train_std, X_val_std = df_transformed[features_std].iloc[train_idx], df_transformed[features_std].iloc[val_idx]
        X_train_mm, X_val_mm = df_transformed[features_mm].iloc[train_idx], df_transformed[features_mm].iloc[val_idx]
        
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # --- A. Multiple Regression ---
        def eval_mr(X_t, X_v):
            mr = LinearRegression()
            mr.fit(X_t, y_train)
            pred = mr.predict(X_v)
            return r2_score(y_val, pred), np.sqrt(mean_squared_error(y_val, pred))
            
        r2_b, rmse_b = eval_mr(X_train_b, X_val_b)
        r2_std, rmse_std = eval_mr(X_train_std, X_val_std)
        r2_mm, rmse_mm = eval_mr(X_train_mm, X_val_mm)
        
        results["Multiple Regression"]["base_r2"].append(r2_b); results["Multiple Regression"]["base_rmse"].append(rmse_b)
        results["Multiple Regression"]["std_r2"].append(r2_std); results["Multiple Regression"]["std_rmse"].append(rmse_std)
        results["Multiple Regression"]["mm_r2"].append(r2_mm); results["Multiple Regression"]["mm_rmse"].append(rmse_mm)
        
        # --- B. Random Forest ---
        def eval_rf(X_t, X_v):
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_t, y_train)
            pred = rf.predict(X_v)
            return r2_score(y_val, pred), np.sqrt(mean_squared_error(y_val, pred))
            
        r2_b, rmse_b = eval_rf(X_train_b, X_val_b)
        r2_std, rmse_std = eval_rf(X_train_std, X_val_std)
        r2_mm, rmse_mm = eval_rf(X_train_mm, X_val_mm)
        
        results["Random Forest"]["base_r2"].append(r2_b); results["Random Forest"]["base_rmse"].append(rmse_b)
        results["Random Forest"]["std_r2"].append(r2_std); results["Random Forest"]["std_rmse"].append(rmse_std)
        results["Random Forest"]["mm_r2"].append(r2_mm); results["Random Forest"]["mm_rmse"].append(rmse_mm)
        
        # --- C. Hybrid Model ---
        def eval_hy(X_t, X_v, phys_cols):
            base_mr = Ridge(alpha=1.0)
            base_mr.fit(X_t[phys_cols], y_train)
            res = y_train - base_mr.predict(X_t[phys_cols])
            corr_rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
            corr_rf.fit(X_t, res)
            pred = base_mr.predict(X_v[phys_cols]) + corr_rf.predict(X_v)
            return r2_score(y_val, pred), np.sqrt(mean_squared_error(y_val, pred))
            
        r2_b, rmse_b = eval_hy(X_train_b, X_val_b, body_metrics)
        r2_std, rmse_std = eval_hy(X_train_std, X_val_std, std_features)
        r2_mm, rmse_mm = eval_hy(X_train_mm, X_val_mm, mm_features)
        
        results["Hybrid Model"]["base_r2"].append(r2_b); results["Hybrid Model"]["base_rmse"].append(rmse_b)
        results["Hybrid Model"]["std_r2"].append(r2_std); results["Hybrid Model"]["std_rmse"].append(rmse_std)
        results["Hybrid Model"]["mm_r2"].append(r2_mm); results["Hybrid Model"]["mm_rmse"].append(rmse_mm)

    print("\n--- 全特徴量の正規化検証 (WaistとHipを削除) (5-Fold CV) ---")
    for model_name, metrics in results.items():
        print(f"\n[{model_name}]")
        print(f"  Base (正規化なし)    : R2 = {np.mean(metrics['base_r2']):.4f}, RMSE = {np.mean(metrics['base_rmse']):.2f} kg")
        print(f"  Standardization(標準化): R2 = {np.mean(metrics['std_r2']):.4f}, RMSE = {np.mean(metrics['std_rmse']):.2f} kg")
        print(f"  Min-Max Scaling      : R2 = {np.mean(metrics['mm_r2']):.4f}, RMSE = {np.mean(metrics['mm_rmse']):.2f} kg")

if __name__ == "__main__":
    main()
