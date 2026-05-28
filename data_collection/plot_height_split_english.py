import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.mixture import GaussianMixture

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
    
    h_raw = df_clean["Height"].values
    
    # 1. GMM Split (2 Components)
    h_data = df_clean[["Height"]].values
    gmm = GaussianMixture(n_components=2, random_state=42)
    gmm.fit(h_data)
    labels = gmm.predict(h_data)
    means = gmm.means_.flatten()
    
    high_label = np.argmax(means)
    df_clean["Is_Tall"] = (labels == high_label).astype(int)
    
    h_low = df_clean[df_clean["Is_Tall"] == 0]["Height"].values
    h_high = df_clean[df_clean["Is_Tall"] == 1]["Height"].values
    
    # 2. Spline 150cm Split & Box-Cox
    knot = 150.0
    mask_high = h_raw > knot
    excess = h_raw[mask_high] - knot
    excess_boxcox, lmbda = stats.boxcox(excess)
    
    # Scale back to keep spline continuity
    min_b, max_b = excess_boxcox.min(), excess_boxcox.max()
    min_e, max_e = excess.min(), excess.max()
    excess_scaled = (excess_boxcox - min_b) / (max_b - min_b) * (max_e - min_e) + min_e
    
    h_trans = h_raw.copy()
    h_trans[mask_high] = knot + excess_scaled
    
    # --- 3. Beautiful 2x2 Plot (Pure English to avoid Font Warning) ---
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("Height Distribution Split and Targeted Box-Cox Analysis", fontsize=16, fontweight='bold', y=0.98)
    
    # A. Top-Left: Full Height showing GMM clusters
    axes[0, 0].hist(h_low, bins=12, color='#1f77b4', alpha=0.7, edgecolor='black', label=f'Low-Height Cluster (Mean={means[1-high_label]:.1f}cm)')
    axes[0, 0].hist(h_high, bins=12, color='#ff7f0e', alpha=0.7, edgecolor='black', label=f'High-Height Cluster (Mean={means[high_label]:.1f}cm)')
    axes[0, 0].set_title("1. Gaussian Mixture Model (GMM) Split (N=118)", fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel("Height (cm)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)
    axes[0, 0].legend()
    
    # B. Bottom-Left: Spline-transformed Full Height
    h_low_spline = h_raw[h_raw <= knot]
    h_high_spline_trans = h_trans[mask_high]
    axes[1, 0].hist(h_low_spline, bins=12, color='#1f77b4', alpha=0.7, edgecolor='black', label='Low Segment (<= 150cm)')
    axes[1, 0].hist(h_high_spline_trans, bins=12, color='#2ca02c', alpha=0.7, edgecolor='black', label='High Segment (Box-Cox Excess)')
    axes[1, 0].axvline(knot, color='red', linestyle='--', linewidth=1.5, label='Knot: 150cm')
    axes[1, 0].set_title("2. Spline Box-Cox Transformed Height (Continuous scale)", fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel("Transformed Height Feature (Height_trans)")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)
    axes[1, 0].legend()
    
    # C. Top-Right: Target High-Segment before Box-Cox (Skewed)
    h_high_raw = h_raw[mask_high]
    axes[0, 1].hist(h_high_raw - knot, bins=12, color='#ff7f0e', alpha=0.7, edgecolor='black', label='Original Excess (>150cm)')
    axes[0, 1].set_title(f"3. High-Segment Excess before Box-Cox\nSkewness = {stats.skew(h_high_raw):.4f} (Positively Skewed)", fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel("Excess Height (Height - 150cm)")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)
    axes[0, 1].legend()
    
    # D. Bottom-Right: Target High-Segment after Box-Cox (Symmetric!)
    axes[1, 1].hist(excess_scaled, bins=12, color='#2ca02c', alpha=0.7, edgecolor='black', label='Box-Cox Transformed Excess')
    axes[1, 1].set_title(f"4. High-Segment Excess after Box-Cox (Lambda={lmbda:.3f})\nSkewness = {stats.skew(excess_scaled):.4f} (Beautifully Symmetric!)", fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel("Symmetric Transformed Excess Height")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)
    axes[1, 1].legend()
    
    plt.tight_layout()
    output_path = os.path.join(base_dir, "plots", "height_split_boxcox_analysis.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"Analysis plot successfully saved to {output_path}")

if __name__ == "__main__":
    main()
