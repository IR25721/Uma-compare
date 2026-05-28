import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler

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
    
    # 日本語フォント設定
    import matplotlib.font_manager as fm
    jp_font = None
    for f in fm.fontManager.ttflist:
        if "Meiryo" in f.name or "Gothic" in f.name or "Yu Gothic" in f.name:
            jp_font = f.name
            break
    if jp_font:
        plt.rcParams['font.family'] = jp_font
        
    # 特徴量変換の実行
    h_raw = df_clean["Height"].values
    h_boxcox, lmbda = stats.boxcox(h_raw)
    
    w_raw = df_clean["Waist"].values
    scaler = StandardScaler()
    w_std = scaler.fit_transform(df_clean[["Waist"]]).flatten()
    
    # プロット設定 (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("特徴量変換前後の分布比較 (Before vs After Transformation)", fontsize=16, fontweight='bold', y=0.98)
    
    # 1. Height Before
    axes[0, 0].hist(h_raw, bins=15, color='#1f77b4', alpha=0.7, edgecolor='black', density=True, label='Histogram')
    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(h_raw)
        x = np.linspace(h_raw.min()-5, h_raw.max()+5, 100)
        axes[0, 0].plot(x, kde(x), color='black', linewidth=1.5, label='KDE')
    except: pass
    axes[0, 0].axvline(h_raw.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {h_raw.mean():.1f}')
    axes[0, 0].set_title(f"変換前: Height (原データ)\n歪度 = {stats.skew(h_raw):.4f} (左偏・右裾長)", fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)
    axes[0, 0].legend()
    
    # 2. Height After (Box-Cox)
    axes[0, 1].hist(h_boxcox, bins=15, color='#2ca02c', alpha=0.7, edgecolor='black', density=True, label='Histogram')
    try:
        kde = gaussian_kde(h_boxcox)
        x = np.linspace(h_boxcox.min()-0.1*(h_boxcox.max()-h_boxcox.min()), h_boxcox.max()+0.1*(h_boxcox.max()-h_boxcox.min()), 100)
        axes[0, 1].plot(x, kde(x), color='black', linewidth=1.5, label='KDE')
    except: pass
    axes[0, 1].axvline(h_boxcox.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {h_boxcox.mean():.1f}')
    axes[0, 1].set_title(f"変換後: Height (Box-Cox変換, Lambda={lmbda:.2f})\n歪度 = {stats.skew(h_boxcox):.4f} (対称な正規分布化)", fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)
    axes[0, 1].legend()
    
    # 3. Waist Before
    axes[1, 0].hist(w_raw, bins=12, color='#ff7f0e', alpha=0.7, edgecolor='black', density=True, label='Histogram')
    try:
        kde = gaussian_kde(w_raw)
        x = np.linspace(w_raw.min()-2, w_raw.max()+2, 100)
        axes[1, 0].plot(x, kde(x), color='black', linewidth=1.5, label='KDE')
    except: pass
    axes[1, 0].axvline(w_raw.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {w_raw.mean():.1f}')
    axes[1, 0].set_title(f"変換前: Waist (原データ)\n標準偏差 = {w_raw.std():.2f} cm (高密度・低分散)", fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)
    axes[1, 0].legend()
    
    # 4. Waist After (Standardized)
    axes[1, 1].hist(w_std, bins=12, color='#9467bd', alpha=0.7, edgecolor='black', density=True, label='Histogram')
    try:
        kde = gaussian_kde(w_std)
        x = np.linspace(w_std.min()-1, w_std.max()+1, 100)
        axes[1, 1].plot(x, kde(x), color='black', linewidth=1.5, label='KDE')
    except: pass
    axes[1, 1].axvline(w_std.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {w_std.mean():.1f}')
    axes[1, 1].set_title(f"変換後: Waist (標準化)\n平均 = 0.0, 標準偏差 = 1.0 (統一スケール化)", fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)
    axes[1, 1].legend()
    
    plt.tight_layout()
    output_path = os.path.join(base_dir, "plots", "transformation_results.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Transformation results plot saved to {output_path}")

if __name__ == "__main__":
    main()
