import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, KFold, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def print_metrics(y_true, y_pred, name):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"--- {name} ---")
    print(f"  R2 (CV一括): {r2:.4f}")
    print(f"  MAE       : {mae:.4f}")
    print(f"  RMSE      : {rmse:.4f}\n")
    return r2

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    
    # 1. データの読み込み
    df_main = pd.read_csv(os.path.join(base_dir, 'data', 'uma_full_data_with_aptitude.csv'))
    df_sex = pd.read_csv(os.path.join(base_dir, 'data', 'uma_sex_data.csv'), header=None, names=['Name', 'Sex'])
    
    df_sex['Name'] = df_sex['Name'].str.strip()
    df_sex['Name'] = df_sex['Name'].replace('ウォッカ', 'ウオッカ')
    
    df = pd.merge(df_main, df_sex, on='Name', how='left')
    
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    
    df_clean['IsMale'] = df_clean['Sex'].apply(lambda x: 0 if pd.notnull(x) and 'Female' in str(x) else 1)
    
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
    
    # 新しい特徴量: Hip / Height 比率（BMI的な指標）
    df_clean['Hip_Height_Ratio'] = df_clean['Hip'] / df_clean['Height']
    # 新しい特徴量: Heightの2乗 (非線形性を補完)
    df_clean['Height_Sq'] = df_clean['Height'] ** 2
    
    # 特徴量セットの定義
    base_features = ["Hip", "Height"] + aptitudes + ["IsMale"]
    ratio_features = base_features + ["Hip_Height_Ratio"]
    all_engineered = ratio_features + ["Height_Sq"]
    
    X_base = df_clean[base_features].values
    X_ratio = df_clean[ratio_features].values
    X_all = df_clean[all_engineered].values
    
    y = df_clean['Mean-Weight'].values
    y_log = np.log(y)
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rf_tuned = RandomForestRegressor(max_depth=7, max_features=1.0, min_samples_leaf=2, min_samples_split=10, n_estimators=100, random_state=42)
    
    print("【アプローチ1: 特徴量エンジニアリング（比率・多項式の追加）】")
    
    # Baseline
    preds_base = cross_val_predict(rf_tuned, X_base, y, cv=cv)
    print_metrics(y, preds_base, "Baseline (Hip, Height, Aptitudes, IsMale)")
    
    # + Ratio
    preds_ratio = cross_val_predict(rf_tuned, X_ratio, y, cv=cv)
    print_metrics(y, preds_ratio, "+ Hip/Height Ratio")
    
    # + Ratio + Sq
    preds_all = cross_val_predict(rf_tuned, X_all, y, cv=cv)
    print_metrics(y, preds_all, "+ Hip/Height Ratio + Height_Sq")
    
    print("【アプローチ2: 目的変数(体重)の対数変換】")
    # Log transform y before fitting
    preds_log_cv = cross_val_predict(rf_tuned, X_base, y_log, cv=cv)
    preds_inv_log = np.exp(preds_log_cv)
    print_metrics(y, preds_inv_log, "Baseline features with Log(y) Transformation")
    
    print("【アプローチ3: より詳細なハイパーパラメータ探索 (GridSearch)】")
    # より細かいグリッドで探索
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 6, 7, 8, 9],
        'min_samples_split': [5, 8, 10, 12],
        'min_samples_leaf': [1, 2, 3],
        'max_features': [0.8, 0.9, 1.0]
    }
    
    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_grid=param_grid,
        cv=cv,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_base, y)
    best_rf = grid_search.best_estimator_
    print(f"最適なパラメータ: {grid_search.best_params_}")
    
    # Best model CV
    preds_best = cross_val_predict(best_rf, X_base, y, cv=cv)
    print_metrics(y, preds_best, "Fine-Tuned Random Forest (Baseline features)")

if __name__ == "__main__":
    main()
