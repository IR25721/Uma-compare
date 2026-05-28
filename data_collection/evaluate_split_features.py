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
    
    df = pd.read_csv(input_csv)
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    
    # Map aptitudes
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    # Standardize Waist
    scaler_w = StandardScaler()
    df_clean["Waist_std"] = scaler_w.fit_transform(df_clean[["Waist"]])
    
    # 1. Create Bifurcated Features (Multi-track)
    knot = 150.0
    h_raw = df_clean["Height"].values
    
    # A: Height_Low (Capped at 150)
    df_clean["Height_Low"] = np.minimum(h_raw, knot)
    
    # B: Height_High_BoxCox (Excess over 150, Box-Cox transformed)
    mask_high = h_raw > knot
    excess = h_raw[mask_high] - knot
    excess_boxcox, lmbda = stats.boxcox(excess)
    
    h_high_feature = np.zeros_like(h_raw)
    h_high_feature[mask_high] = excess_boxcox
    df_clean["Height_High_BoxCox"] = h_high_feature
    
    # C: Is_Tall dummy
    df_clean["Is_Tall"] = mask_high.astype(int)
    
    # 2. Visualize the Feature Engineering
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Feature Engineering: Bifurcated Height Tracking (Pure English)", fontsize=16, fontweight='bold', y=0.98)
    
    # Left: Height_Low vs Original Height
    axes[0].scatter(h_raw, df_clean["Height_Low"], color='#1f77b4', alpha=0.6, edgecolor='k')
    axes[0].axvline(knot, color='red', linestyle='--', label=f'Knot: {knot}cm')
    axes[0].set_title("Track 1: Height_Low Feature", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Original Height (cm)")
    axes[0].set_ylabel("Height_Low Value (cm)")
    axes[0].legend()
    
    # Right: Height_High_BoxCox vs Original Height
    axes[1].scatter(h_raw, df_clean["Height_High_BoxCox"], color='#2ca02c', alpha=0.6, edgecolor='k')
    axes[1].axvline(knot, color='red', linestyle='--', label=f'Knot: {knot}cm')
    axes[1].set_title(f"Track 2: Height_High_BoxCox Feature (Lambda={lmbda:.3f})", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Original Height (cm)")
    axes[1].set_ylabel("Height_High_BoxCox Value")
    axes[1].legend()
    
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "bifurcated_height_features.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"Feature visualization saved to {output_plot}")
    
    # 3. Model Evaluation (5-Fold CV)
    features_base = ["Bust", "Waist", "Hip", "Height"] + aptitudes
    features_trans = ["Bust", "Waist_std", "Hip", "Height_Low", "Height_High_BoxCox", "Is_Tall"] + aptitudes
    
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
        phys_cols = ["Bust", "Waist_std", "Hip", "Height_Low", "Height_High_BoxCox", "Is_Tall"]
        base_t.fit(X_train_t[phys_cols], y_train)
        res_t = y_train - base_t.predict(X_train_t[phys_cols])
        corr_t = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        corr_t.fit(X_train_t, res_t)
        pred_t = base_t.predict(X_val_t[phys_cols]) + corr_t.predict(X_val_t)
        results["Hybrid Model"]["after_r2"].append(r2_score(y_val, pred_t))
        
    print("\n--- 5-Fold CV Evaluation (Bifurcated Features) ---")
    for name, metrics in results.items():
        b_r2 = np.mean(metrics["before_r2"])
        a_r2 = np.mean(metrics["after_r2"])
        print(f"{name}: Before R2 = {b_r2:.4f} -> After R2 = {a_r2:.4f} (Change: {a_r2 - b_r2:+.4f})")

if __name__ == "__main__":
    main()
