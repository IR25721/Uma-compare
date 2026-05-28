import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import lightgbm as lgb

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    df = pd.read_csv(input_csv)
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
    
    y = df_clean["Mean-Weight"].values
    feature_names = ["Hip", "Height"] + aptitudes
    X = df_clean[feature_names].values
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # ===== Baseline: RF (tuned) =====
    rf_tuned = RandomForestRegressor(
        max_depth=7, max_features=1.0, min_samples_leaf=2,
        min_samples_split=10, n_estimators=100, random_state=42
    )
    
    # ===== XGBoost GridSearch =====
    xgb_param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [2, 3, 5],
        'learning_rate': [0.01, 0.05, 0.1],
        'min_child_weight': [3, 5, 10],
        'subsample': [0.7, 1.0],
        'colsample_bytree': [0.7, 1.0],
        'reg_alpha': [0, 1.0],
        'reg_lambda': [1.0, 10.0]
    }
    
    from sklearn.model_selection import RandomizedSearchCV
    print("XGBoost: Randomized Search (50 iters)...")
    xgb_model = xgb.XGBRegressor(random_state=42, verbosity=0)
    xgb_gs = RandomizedSearchCV(xgb_model, xgb_param_grid, n_iter=50, cv=kf, scoring='r2', n_jobs=-1, random_state=42)
    xgb_gs.fit(X, y)
    xgb_best = xgb_gs.best_estimator_
    print(f"  Best params: {xgb_gs.best_params_}")
    
    # ===== LightGBM GridSearch =====
    lgb_param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [2, 3, 5, -1],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [7, 15, 31],
        'min_child_samples': [5, 10, 20],
        'subsample': [0.7, 1.0],
        'colsample_bytree': [0.7, 1.0],
        'reg_alpha': [0, 1.0],
        'reg_lambda': [1.0, 10.0]
    }
    
    print("LightGBM: Randomized Search (50 iters)...")
    lgb_model = lgb.LGBMRegressor(random_state=42, verbosity=-1)
    lgb_gs = RandomizedSearchCV(lgb_model, lgb_param_grid, n_iter=50, cv=kf, scoring='r2', n_jobs=-1, random_state=42)
    lgb_gs.fit(X, y)
    lgb_best = lgb_gs.best_estimator_
    print(f"  Best params: {lgb_gs.best_params_}")
    
    # ===== Compare all three =====
    print("\n" + "=" * 70)
    print("FINAL COMPARISON: RF (tuned) vs XGBoost (tuned) vs LightGBM (tuned)")
    print("=" * 70)
    
    models = {
        "RF (tuned)": rf_tuned,
        "XGBoost (tuned)": xgb_best,
        "LightGBM (tuned)": lgb_best,
    }
    
    for name, model in models.items():
        y_pred = cross_val_predict(model, X, y, cv=kf)
        r2 = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        slope = np.polyfit(y, y_pred, 1)[0]
        print(f"  {name:20s}  R2={r2:.4f}  MAE={mae:.2f}kg  RMSE={rmse:.2f}kg  Slope={slope:.3f}")

if __name__ == "__main__":
    main()
