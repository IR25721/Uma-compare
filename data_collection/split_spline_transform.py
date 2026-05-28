import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    df_clean = df.dropna(subset=body_metrics + ["Mean-Weight"]).copy()
    
    # 1. 高度な片側スプライン型Box-Cox変換の設計
    # 境界（ノット）を 150.0 cm とする (低身長グループと高身長グループの境目付近)
    knot = 150.0
    h_raw = df_clean["Height"].values
    h_trans = h_raw.copy()
    
    # 150cmより大きい高身長データの超過分を抽出
    mask_high = h_raw > knot
    excess = h_raw[mask_high] - knot
    
    # 超過分のみに対して Box-Cox 変換を施す (右裾の長い歪みを除去)
    excess_boxcox, lmbda = stats.boxcox(excess)
    
    # スケール断絶（不連続）を防ぐため、Box-Cox変換後の値の範囲を、
    # 元の超過分の範囲 [min(excess), max(excess)] に線形スケーリングして接続を滑らかにする
    min_b, max_b = excess_boxcox.min(), excess_boxcox.max()
    min_e, max_e = excess.min(), excess.max()
    
    # 接続点での不連続を防ぐスケーリング
    excess_scaled = (excess_boxcox - min_b) / (max_b - min_b) * (max_e - min_e) + min_e
    
    # 変換後の超過分を結合
    h_trans[mask_high] = knot + excess_scaled
    df_clean["Height_trans"] = h_trans
    
    # 歪度の測定
    skew_raw_high = stats.skew(h_raw[mask_high])
    skew_trans_high = stats.skew(excess_scaled)
    
    print("--- スプライン型片側Box-Cox変換結果 ---")
    print(f"高身長側（>150cm）元の歪度: {skew_raw_high:.4f}")
    print(f"高身長側（>150cm）Box-Cox変換後 歪度: {skew_trans_high:.4f} (Lambda={lmbda:.4f})")
    print(f"全体の歪度: 変換前={stats.skew(h_raw):.4f} -> 変換後={stats.skew(h_trans):.4f}")
    
    # 2. 可視化グラフの描画
    import matplotlib.font_manager as fm
    jp_font = None
    for f in fm.fontManager.ttflist:
        if "Meiryo" in f.name or "Gothic" in f.name or "Yu Gothic" in f.name:
            jp_font = f.name
            break
    if jp_font: plt.rcParams['font.family'] = jp_font
        
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("身長（Height）の150cm境界による分離と高身長超過分のBox-Coxスプライン変換", fontsize=15, fontweight='bold', y=0.98)
    
    # 左: 変換前（150cm以下と150cm超で色分け表示）
    h_low = h_raw[h_raw <= knot]
    h_high = h_raw[h_raw > knot]
    axes[0].hist(h_low, bins=12, color='#1f77b4', alpha=0.7, edgecolor='black', label=f'低身長セグメント (<=150cm, N={len(h_low)})')
    axes[0].hist(h_high, bins=12, color='#ff7f0e', alpha=0.7, edgecolor='black', label=f'高身長セグメント (>150cm, N={len(h_high)}, Skew={skew_raw_high:.2f})')
    axes[0].axvline(knot, color='red', linestyle='--', linewidth=1.5, label='境界線: 150cm')
    axes[0].set_title("変換前: 身長のセグメント分割", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("身長 (cm)")
    axes[0].set_ylabel("人数 (Count)")
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend()
    
    # 右: 変換・スケーリング後
    axes[1].hist(h_low, bins=12, color='#1f77b4', alpha=0.7, edgecolor='black', label='低身長セグメント (そのまま)')
    axes[1].hist(h_trans[mask_high], bins=12, color='#2ca02c', alpha=0.7, edgecolor='black', label=f'高身長セグメント (超過分Box-Cox変換, Skew={skew_trans_high:.2f})')
    axes[1].axvline(knot, color='red', linestyle='--', linewidth=1.5, label='境界線: 150cm')
    axes[1].set_title("変換後: 高身長側の超過分のみBox-Cox変換（スケール滑らか結合）", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("変換・統合後の身長特徴量 (Height_trans)")
    axes[1].set_ylabel("人数 (Count)")
    axes[1].grid(True, linestyle='--', alpha=0.5)
    axes[1].legend()
    
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "split_spline_results.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"Spline-like distribution plot saved to {output_plot}")
    
    # 3. モデル精度評価 (5-Fold CV)
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    scaler_w = StandardScaler()
    df_clean["Waist_std"] = scaler_w.fit_transform(df_clean[["Waist"]])
    
    # ダミー変数Is_Tallも追加して線形モデルを助ける
    df_clean["Is_Tall"] = (df_clean["Height"] > knot).astype(int)
    
    features_base = ["Bust", "Waist", "Hip", "Height"] + aptitudes
    # 変換後: 連続スプライン特徴量 + ダミー変数
    features_trans = ["Bust", "Waist_std", "Hip", "Height_trans", "Is_Tall"] + aptitudes
    
    y = df_clean["Mean-Weight"]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"before_r2": [], "after_r2": []},
        "Random Forest": {"before_r2": [], "after_r2": []},
        "Hybrid Model": {"before_r2": [], "after_r2": []}
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(df_clean)):
        X_train_b, X_val_b = df_clean[features_base].iloc[train_idx], df_clean[features_base].iloc[val_idx]
        X_train_t, X_val_t = df_clean[features_trans].iloc[train_idx], df_clean[features_trans].iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Multiple Regression
        mr_b = LinearRegression()
        mr_b.fit(X_train_b, y_train)
        results["Multiple Regression"]["before_r2"].append(r2_score(y_val, mr_b.predict(X_val_b)))
        
        mr_t = LinearRegression()
        mr_t.fit(X_train_t, y_train)
        results["Multiple Regression"]["after_r2"].append(r2_score(y_val, mr_t.predict(X_val_t)))
        
        # Random Forest
        rf_b = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_b.fit(X_train_b, y_train)
        results["Random Forest"]["before_r2"].append(r2_score(y_val, rf_b.predict(X_val_b)))
        
        rf_t = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_t.fit(X_train_t, y_train)
        results["Random Forest"]["after_r2"].append(r2_score(y_val, rf_t.predict(X_val_t)))
        
        # Hybrid Model
        base_b = Ridge(alpha=1.0)
        base_b.fit(X_train_b[["Bust", "Waist", "Hip", "Height"]], y_train)
        res_b = y_train - base_b.predict(X_train_b[["Bust", "Waist", "Hip", "Height"]])
        corr_b = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        corr_b.fit(X_train_b, res_b)
        pred_b = base_b.predict(X_val_b[["Bust", "Waist", "Hip", "Height"]]) + corr_b.predict(X_val_b)
        results["Hybrid Model"]["before_r2"].append(r2_score(y_val, pred_b))
        
        base_t = Ridge(alpha=1.0)
        phys_cols = ["Bust", "Waist_std", "Hip", "Height_trans", "Is_Tall"]
        base_t.fit(X_train_t[phys_cols], y_train)
        res_t = y_train - base_t.predict(X_train_t[phys_cols])
        corr_t = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        corr_t.fit(X_train_t, res_t)
        pred_t = base_t.predict(X_val_t[phys_cols]) + corr_t.predict(X_val_t)
        results["Hybrid Model"]["after_r2"].append(r2_score(y_val, pred_t))
        
    print("\n--- 5-Fold CV 精度変化結果 (スプライン接続後) ---")
    for name, metrics in results.items():
        b_r2 = np.mean(metrics["before_r2"])
        a_r2 = np.mean(metrics["after_r2"])
        print(f"{name}: Before R2 = {b_r2:.4f} -> After R2 = {a_r2:.4f} (Change: {a_r2 - b_r2:+.4f})")

if __name__ == "__main__":
    main()
