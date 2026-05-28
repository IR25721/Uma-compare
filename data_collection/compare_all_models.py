import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression, Ridge, BayesianRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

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
    best_features = ["Hip", "Height"] + aptitudes
    X = df_clean[best_features].values
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Define all models
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=1)": Ridge(alpha=1.0),
        "Ridge (alpha=10)": Ridge(alpha=10.0),
        "Bayesian Ridge": Pipeline([('scaler', StandardScaler()), ('model', BayesianRidge())]),
        "RF (default)": RandomForestRegressor(n_estimators=100, random_state=42),
        "RF (tuned)": RandomForestRegressor(
            max_depth=7, max_features=1.0, min_samples_leaf=2,
            min_samples_split=10, n_estimators=100, random_state=42
        ),
        "RF (deep)": RandomForestRegressor(
            max_depth=None, max_features=1.0, min_samples_leaf=1,
            min_samples_split=2, n_estimators=300, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, min_samples_leaf=4,
            learning_rate=0.05, random_state=42
        ),
        "GB (tuned)": GradientBoostingRegressor(
            n_estimators=200, max_depth=2, min_samples_leaf=5,
            learning_rate=0.03, subsample=0.8, random_state=42
        ),
    }
    
    results = []
    
    for name, model in models.items():
        y_pred = cross_val_predict(model, X, y, cv=kf)
        r2 = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        slope = np.polyfit(y, y_pred, 1)[0]
        
        results.append({
            'Model': name,
            'R2': r2,
            'MAE': mae,
            'RMSE': rmse,
            'Slope': slope
        })
    
    # Sort by R2 descending
    results_df = pd.DataFrame(results).sort_values('R2', ascending=False).reset_index(drop=True)
    results_df.index += 1  # 1-indexed rank
    
    print("=" * 75)
    print("COMPREHENSIVE MODEL COMPARISON (5-Fold CV, Features: Hip+Height+Aptitudes)")
    print("=" * 75)
    print(f"Dataset: {len(y)} samples")
    print(f"Target: Mean-Weight (range: {y.min():.1f} - {y.max():.1f} kg)")
    print()
    print(results_df.to_string(
        float_format=lambda x: f"{x:.4f}",
        index_names=False
    ))

if __name__ == "__main__":
    main()
