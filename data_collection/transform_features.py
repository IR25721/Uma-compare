import os
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    
    # 欠損値排除
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    # --- 1. Heightの変換評価 ---
    h_raw = df_clean["Height"].values
    skew_raw = stats.skew(h_raw)
    
    # LOG変換
    h_log = np.log(h_raw)
    skew_log = stats.skew(h_log)
    
    # Box-Cox変換
    h_boxcox, lmbda = stats.boxcox(h_raw)
    skew_boxcox = stats.skew(h_boxcox)
    
    print("--- Heightの分布変換テスト (歪度: Skewness) ---")
    print(f"原データ (Raw):        歪度 = {skew_raw:.4f} (右裾が長い/正の歪み)")
    print(f"LOG変換 (Log):        歪度 = {skew_log:.4f}")
    print(f"Box-Cox変換 (Lambda={lmbda:.4f}): 歪度 = {skew_boxcox:.4f}")
    
    # 最も歪度が0に近い（対称な）変換を選択
    best_height = "raw"
    h_transformed = h_raw
    if abs(skew_log) < abs(skew_raw) and abs(skew_log) < abs(skew_boxcox):
        best_height = "log"
        h_transformed = h_log
        print("-> 最も歪度を改善する変換: LOG変換")
    elif abs(skew_boxcox) < abs(skew_raw):
        best_height = "boxcox"
        h_transformed = h_boxcox
        print("-> 最も歪度を改善する変換: Box-Cox変換")
    else:
        print("-> 変換による歪度改善は見られませんでした。原データを使用します。")
        
    # --- 2. Waistの標準化と特徴量の準備 ---
    df_transformed = df_clean.copy()
    df_transformed["Height_trans"] = h_transformed
    
    # Waistの標準化 (平均0, 標準偏差1)
    scaler_w = StandardScaler()
    df_transformed["Waist_std"] = scaler_w.fit_transform(df_transformed[["Waist"]])
    
    # 特徴量セットの定義
    # Base (Before)
    features_base = ["Bust", "Waist", "Hip", "Height"] + aptitudes
    # Transformed (After)
    features_trans = ["Bust", "Waist_std", "Hip", "Height_trans"] + aptitudes
    
    y = df_clean["Mean-Weight"]
    
    # --- 3. 5-Fold CV による精度比較評価 ---
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"before_r2": [], "after_r2": [], "before_rmse": [], "after_rmse": []},
        "Random Forest": {"before_r2": [], "after_r2": [], "before_rmse": [], "after_rmse": []},
        "Hybrid Model": {"before_r2": [], "after_r2": [], "before_rmse": [], "after_rmse": []}
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(df_transformed)):
        # Base Data Split
        X_train_b, X_val_b = df_transformed[features_base].iloc[train_idx], df_transformed[features_base].iloc[val_idx]
        # Transformed Data Split
        X_train_t, X_val_t = df_transformed[features_trans].iloc[train_idx], df_transformed[features_trans].iloc[val_idx]
        
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # --- A. Multiple Regression ---
        # Before
        mr_b = LinearRegression()
        mr_b.fit(X_train_b, y_train)
        pred_mr_b = mr_b.predict(X_val_b)
        results["Multiple Regression"]["before_r2"].append(r2_score(y_val, pred_mr_b))
        results["Multiple Regression"]["before_rmse"].append(np.sqrt(mean_squared_error(y_val, pred_mr_b)))
        
        # After
        mr_t = LinearRegression()
        mr_t.fit(X_train_t, y_train)
        pred_mr_t = mr_t.predict(X_val_t)
        results["Multiple Regression"]["after_r2"].append(r2_score(y_val, pred_mr_t))
        results["Multiple Regression"]["after_rmse"].append(np.sqrt(mean_squared_error(y_val, pred_mr_t)))
        
        # --- B. Random Forest ---
        # Before
        rf_b = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_b.fit(X_train_b, y_train)
        pred_rf_b = rf_b.predict(X_val_b)
        results["Random Forest"]["before_r2"].append(r2_score(y_val, pred_rf_b))
        results["Random Forest"]["before_rmse"].append(np.sqrt(mean_squared_error(y_val, pred_rf_b)))
        
        # After
        rf_t = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_t.fit(X_train_t, y_train)
        pred_rf_t = rf_t.predict(X_val_t)
        results["Random Forest"]["after_r2"].append(r2_score(y_val, pred_rf_t))
        results["Random Forest"]["after_rmse"].append(np.sqrt(mean_squared_error(y_val, pred_rf_t)))
        
        # --- C. Hybrid Model ---
        # Before
        base_mr_b = Ridge(alpha=1.0)
        base_mr_b.fit(X_train_b[["Bust", "Waist", "Hip", "Height"]], y_train)
        res_b = y_train - base_mr_b.predict(X_train_b[["Bust", "Waist", "Hip", "Height"]])
        corr_rf_b = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        corr_rf_b.fit(X_train_b, res_b)
        
        pred_hy_b = base_mr_b.predict(X_val_b[["Bust", "Waist", "Hip", "Height"]]) + corr_rf_b.predict(X_val_b)
        results["Hybrid Model"]["before_r2"].append(r2_score(y_val, pred_hy_b))
        results["Hybrid Model"]["before_rmse"].append(np.sqrt(mean_squared_error(y_val, pred_hy_b)))
        
        # After
        base_mr_t = Ridge(alpha=1.0)
        base_mr_t.fit(X_train_t[["Bust", "Waist_std", "Hip", "Height_trans"]], y_train)
        res_t = y_train - base_mr_t.predict(X_train_t[["Bust", "Waist_std", "Hip", "Height_trans"]])
        corr_rf_t = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        corr_rf_t.fit(X_train_t, res_t)
        
        pred_hy_t = base_mr_t.predict(X_val_t[["Bust", "Waist_std", "Hip", "Height_trans"]]) + corr_rf_t.predict(X_val_t)
        results["Hybrid Model"]["after_r2"].append(r2_score(y_val, pred_hy_t))
        results["Hybrid Model"]["after_rmse"].append(np.sqrt(mean_squared_error(y_val, pred_hy_t)))
        
    print("\n--- 5-Fold CV 精度変化の検証結果 ---")
    for model_name, metrics in results.items():
        b_r2 = np.mean(metrics["before_r2"])
        a_r2 = np.mean(metrics["after_r2"])
        b_rmse = np.mean(metrics["before_rmse"])
        a_rmse = np.mean(metrics["after_rmse"])
        
        diff_r2 = a_r2 - b_r2
        diff_rmse = a_rmse - b_rmse
        
        print(f"\n[{model_name}]")
        print(f"  変換前: R2 = {b_r2:.4f}, RMSE = {b_rmse:.2f} kg")
        print(f"  変換後: R2 = {a_r2:.4f}, RMSE = {a_rmse:.2f} kg")
        print(f"  変化量: R2向上 = {diff_r2:+.4f}, RMSE低減 = {diff_rmse:+.2f} kg")

if __name__ == "__main__":
    main()
