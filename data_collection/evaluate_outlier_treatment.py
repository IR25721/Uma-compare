import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def print_metrics(y_true, y_pred, name, n_samples):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"--- {name} (n={n_samples}) ---")
    print(f"  R2 (CV一括): {r2:.4f}")
    print(f"  MAE       : {mae:.4f}")
    print(f"  RMSE      : {rmse:.4f}\n")
    return r2

def apply_iqr_clip(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return series.clip(lower=lower_bound, upper=upper_bound)

def get_iqr_mask(df, columns):
    mask = pd.Series(True, index=df.index)
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        col_mask = (df[col] >= lower_bound) & (df[col] <= upper_bound)
        mask = mask & col_mask
    return mask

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
    
    # 使用する特徴量
    features = ["Hip", "Height"] + aptitudes + ["IsMale"]
    target = "Mean-Weight"
    
    # 外れ値検出の対象 (連続値)
    continuous_cols = ["Hip", "Height", "Mean-Weight"]
    
    # --- A. ベースライン (外れ値処理なし) ---
    X_base = df_clean[features].values
    y_base = df_clean[target].values
    
    # --- B. 四分位範囲(IQR)による外れ値の除外 ---
    mask = get_iqr_mask(df_clean, continuous_cols)
    df_removed = df_clean[mask].copy()
    print(f"外れ値として除外されたサンプル数: {len(df_clean) - len(df_removed)} 件")
    X_removed = df_removed[features].values
    y_removed = df_removed[target].values
    
    # --- C. 四分位範囲(IQR)によるクリッピング (Winsorization) ---
    df_clipped = df_clean.copy()
    for col in continuous_cols:
        df_clipped[col] = apply_iqr_clip(df_clipped[col])
    X_clipped = df_clipped[features].values
    y_clipped = df_clipped[target].values

    # 評価の設定
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rf_tuned = RandomForestRegressor(max_depth=5, max_features=0.8, min_samples_leaf=2, min_samples_split=10, n_estimators=100, random_state=42)
    
    print("\n【検証: 四分位範囲(IQR)を用いた外れ値処理の効果】")
    
    # 1. Base
    preds_base = cross_val_predict(rf_tuned, X_base, y_base, cv=cv)
    print_metrics(y_base, preds_base, "Baseline (処理なし)", len(y_base))
    
    # 2. IQR Removed
    # n_splits may need adjustment if dataset gets too small, but 5 is fine for ~110 samples
    preds_removed = cross_val_predict(rf_tuned, X_removed, y_removed, cv=cv)
    print_metrics(y_removed, preds_removed, "IQR Outliers Removed (除外)", len(y_removed))
    
    # 3. IQR Clipped
    preds_clipped = cross_val_predict(rf_tuned, X_clipped, y_clipped, cv=cv)
    print_metrics(y_clipped, preds_clipped, "IQR Outliers Clipped (クリッピング)", len(y_clipped))

if __name__ == "__main__":
    main()
