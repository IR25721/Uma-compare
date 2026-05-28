import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def evaluate_model(model, X, y, cv, name):
    preds = cross_val_predict(model, X, y, cv=cv)
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    print(f"--- {name} ---")
    print(f"  R2 (CV一括): {r2:.4f}")
    print(f"  MAE       : {mae:.4f}")
    print(f"  RMSE      : {rmse:.4f}\n")
    return r2, mae, rmse

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    
    # 1. データの読み込み
    df_main = pd.read_csv(os.path.join(base_dir, 'data', 'uma_full_data_with_aptitude.csv'))
    df_sex = pd.read_csv(os.path.join(base_dir, 'data', 'uma_sex_data.csv'), header=None, names=['Name', 'Sex'])
    
    df_sex['Name'] = df_sex['Name'].str.strip()
    df_sex['Name'] = df_sex['Name'].replace('ウォッカ', 'ウオッカ')
    
    # 結合
    df = pd.merge(df_main, df_sex, on='Name', how='left')
    
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    
    # Sex
    df_clean['IsMale'] = df_clean['Sex'].apply(lambda x: 0 if pd.notnull(x) and 'Female' in str(x) else 1)
    
    # Aptitudes
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
    
    # 今回使う特徴量 (ベスト特徴量)
    target_body_metrics = ["Hip", "Height"]
    categorical_features = aptitudes + ["IsMale"]
    all_features = target_body_metrics + categorical_features
    
    y = df_clean['Mean-Weight'].values
    
    # 2. 特徴量の正規化
    df_transformed = df_clean.copy()
    
    # Min-Max Scaling (対象は Hip, Height のみ)
    scaler_mm = MinMaxScaler()
    df_transformed[[f"{m}_mm" for m in target_body_metrics]] = scaler_mm.fit_transform(df_transformed[target_body_metrics])
    
    X_base = df_transformed[all_features].values
    
    # 正規化後の特徴量セット (Hip, Height が正規化されている)
    mm_features = [f"{m}_mm" for m in target_body_metrics] + categorical_features
    X_mm = df_transformed[mm_features].values
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    print("【検証1: 過去のベストモデル (チューニング済 ランダムフォレスト)】")
    rf_tuned = RandomForestRegressor(max_depth=7, max_features=1.0, min_samples_leaf=2, min_samples_split=10, n_estimators=100, random_state=42)
    # RFは正規化不要だが一応ベースラインとして
    evaluate_model(rf_tuned, X_base, y, cv, "Random Forest Tuned (正規化なし)")
    
    print("【検証2: ハイブリッドモデル (Ridge回帰 + Random Forest残差補正)】")
    # Custom hybrid model logic compatible with cross_val_predict
    # We will do manual CV for Hybrid model since it is composite
    
    hy_base_preds = np.zeros_like(y)
    hy_mm_preds = np.zeros_like(y)
    
    # Indices for physical features within the feature arrays
    phys_idx_base = [all_features.index(f) for f in target_body_metrics]
    phys_idx_mm = [mm_features.index(f) for f in [f"{m}_mm" for m in target_body_metrics]]
    
    for train_idx, val_idx in cv.split(X_base):
        y_t, y_v = y[train_idx], y[val_idx]
        
        # --- Base Data Hybrid ---
        X_t_b, X_v_b = X_base[train_idx], X_base[val_idx]
        ridge_b = Ridge(alpha=1.0)
        ridge_b.fit(X_t_b[:, phys_idx_base], y_t)
        res_b = y_t - ridge_b.predict(X_t_b[:, phys_idx_base])
        
        rf_corr_b = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        rf_corr_b.fit(X_t_b, res_b)
        
        hy_base_preds[val_idx] = ridge_b.predict(X_v_b[:, phys_idx_base]) + rf_corr_b.predict(X_v_b)
        
        # --- Min-Max Data Hybrid ---
        X_t_mm, X_v_mm = X_mm[train_idx], X_mm[val_idx]
        ridge_mm = Ridge(alpha=1.0)
        ridge_mm.fit(X_t_mm[:, phys_idx_mm], y_t)
        res_mm = y_t - ridge_mm.predict(X_t_mm[:, phys_idx_mm])
        
        rf_corr_mm = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        rf_corr_mm.fit(X_t_mm, res_mm)
        
        hy_mm_preds[val_idx] = ridge_mm.predict(X_v_mm[:, phys_idx_mm]) + rf_corr_mm.predict(X_v_mm)
        
    def print_hy_metrics(preds, name):
        r2 = r2_score(y, preds)
        mae = mean_absolute_error(y, preds)
        rmse = np.sqrt(mean_squared_error(y, preds))
        print(f"--- {name} ---")
        print(f"  R2 (CV一括): {r2:.4f}")
        print(f"  MAE       : {mae:.4f}")
        print(f"  RMSE      : {rmse:.4f}\n")
        return r2, mae, rmse

    print_hy_metrics(hy_base_preds, "Hybrid Model (正規化なし)")
    print_hy_metrics(hy_mm_preds, "Hybrid Model (Min-Max Scaling)")

if __name__ == "__main__":
    main()
