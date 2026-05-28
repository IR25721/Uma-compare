import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.mixture import GaussianMixture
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
    
    # 1. GMM (混合ガウス分布) による身長の2クラスへの分離
    h_data = df_clean[["Height"]].values
    gmm = GaussianMixture(n_components=2, random_state=42)
    gmm.fit(h_data)
    
    # 所属クラスタの予測 (0 または 1)
    labels = gmm.predict(h_data)
    means = gmm.means_.flatten()
    
    # 平均身長が大きい方を「高身長グループ (Is_Tall = 1)」とする
    high_group_label = np.argmax(means)
    low_group_label = 1 - high_group_label
    
    df_clean["Is_Tall"] = (labels == high_group_label).astype(int)
    
    # 各グループの身長データを抽出
    h_low = df_clean[df_clean["Is_Tall"] == 0]["Height"].values
    h_high = df_clean[df_clean["Is_Tall"] == 1]["Height"].values
    
    # 2. 高身長グループのみを Box-Cox 変換
    h_high_boxcox, lmbda = stats.boxcox(h_high)
    
    # 歪度の変化を出力
    print("--- 身長の2グループ分離と片側Box-Cox変換結果 ---")
    print(f"低身長グループの平均値: {means[low_group_label]:.2f} cm (N={len(h_low)})")
    print(f"高身長グループの平均値: {means[high_group_label]:.2f} cm (N={len(h_high)})")
    print(f"低身長グループ 歪度: {stats.skew(h_low):.4f}")
    print(f"高身長グループ 変換前 歪度: {stats.skew(h_high):.4f}")
    print(f"高身長グループ Box-Cox変換後 歪度: {stats.skew(h_high_boxcox):.4f} (Lambda={lmbda:.4f})")
    
    # 3. 特徴量の統合 (高身長側はBox-Cox変換値、低身長側は元の値)
    df_clean["Height_trans"] = df_clean["Height"].copy()
    df_clean.loc[df_clean["Is_Tall"] == 1, "Height_trans"] = h_high_boxcox
    
    # 4. 可視化グラフの描画 (Before vs After)
    import matplotlib.font_manager as fm
    jp_font = None
    for f in fm.fontManager.ttflist:
        if "Meiryo" in f.name or "Gothic" in f.name or "Yu Gothic" in f.name:
            jp_font = f.name
            break
    if jp_font:
        plt.rcParams['font.family'] = jp_font
        
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("身長（Height）の2グループ分離と高身長側のBox-Cox変換", fontsize=15, fontweight='bold', y=0.98)
    
    # 左: 変換前の2つの分布 (GMMでの色分け表示)
    axes[0].hist(h_low, bins=12, color='#1f77b4', alpha=0.7, edgecolor='black', label=f'低身長グループ (Mean={means[low_group_label]:.1f}cm, N={len(h_low)})')
    axes[0].hist(h_high, bins=12, color='#ff7f0e', alpha=0.7, edgecolor='black', label=f'高身長グループ (Mean={means[high_group_label]:.1f}cm, N={len(h_high)}, Skew={stats.skew(h_high):.2f})')
    axes[0].set_title("変換前: GMMによる身長分布の2分割", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("身長 (cm)")
    axes[0].set_ylabel("人数 (Count)")
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend()
    
    # 右: 片側変換後の分布
    axes[1].hist(h_low, bins=12, color='#1f77b4', alpha=0.7, edgecolor='black', label='低身長グループ (Rawスケール)')
    axes[1].hist(h_high_boxcox, bins=12, color='#2ca02c', alpha=0.7, edgecolor='black', label=f'高身長グループ (Box-Cox変換, Skew={stats.skew(h_high_boxcox):.2f})')
    axes[1].set_title(f"変換後: 高身長グループのみBox-Cox変換 (Lambda={lmbda:.2f})", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("変換後の身長（高身長側はBox-Cox変換スケール）")
    axes[1].set_ylabel("人数 (Count)")
    axes[1].grid(True, linestyle='--', alpha=0.5)
    axes[1].legend()
    
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "split_transformation_results.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"Distribution comparison plot saved to {output_plot}")
    
    # 5. モデル精度評価 (5-Fold CV)
    # 適性値のエンコード
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    scaler_w = StandardScaler()
    df_clean["Waist_std"] = scaler_w.fit_transform(df_clean[["Waist"]])
    
    # 評価特徴量セット
    # 変換前 (Base)
    features_base = ["Bust", "Waist", "Hip", "Height"] + aptitudes
    # 変換後 (After - 混合身長 + Is_Tallダミー変数)
    features_trans = ["Bust", "Waist_std", "Hip", "Height_trans", "Is_Tall"] + aptitudes
    
    y = df_clean["Mean-Weight"]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Multiple Regression": {"before_r2": [], "after_r2": [], "before_rmse": [], "after_rmse": []},
        "Random Forest": {"before_r2": [], "after_r2": [], "before_rmse": [], "after_rmse": []},
        "Hybrid Model": {"before_r2": [], "after_r2": [], "before_rmse": [], "after_rmse": []}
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
        
    print("\n--- 5-Fold CV 精度変化結果 ---")
    for name, metrics in results.items():
        b_r2 = np.mean(metrics["before_r2"])
        a_r2 = np.mean(metrics["after_r2"])
        print(f"{name}: Before R2 = {b_r2:.4f} -> After R2 = {a_r2:.4f} (Change: {a_r2 - b_r2:+.4f})")

if __name__ == "__main__":
    main()
