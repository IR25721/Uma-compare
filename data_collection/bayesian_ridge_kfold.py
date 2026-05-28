import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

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
    
    # Collect results per fold
    fold_data = []
    all_y_actual = []
    all_y_pred = []
    all_y_std = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Standardize features (important for Bayesian Ridge)
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_val_sc = scaler.transform(X_val)
        
        # Bayesian Ridge Regression
        model = BayesianRidge(compute_score=True)
        model.fit(X_train_sc, y_train)
        
        # Predict with uncertainty
        y_pred, y_std = model.predict(X_val_sc, return_std=True)
        
        r2 = r2_score(y_val, y_pred)
        
        # 95% credible interval
        y_lower = y_pred - 1.96 * y_std
        y_upper = y_pred + 1.96 * y_std
        
        # Coverage: how many actual values fall within the 95% CI
        coverage = np.mean((y_val >= y_lower) & (y_val <= y_upper)) * 100
        
        fold_data.append({
            'y_val': y_val, 'y_pred': y_pred, 'y_std': y_std,
            'y_lower': y_lower, 'y_upper': y_upper,
            'r2': r2, 'coverage': coverage
        })
        
        all_y_actual.extend(y_val)
        all_y_pred.extend(y_pred)
        all_y_std.extend(y_std)
        
        print(f"Fold {fold+1}: R2={r2:.4f}, Mean CI width={np.mean(y_upper - y_lower):.2f}kg, Coverage={coverage:.1f}%")
    
    all_y_actual = np.array(all_y_actual)
    all_y_pred = np.array(all_y_pred)
    all_y_std = np.array(all_y_std)
    
    overall_r2 = r2_score(all_y_actual, all_y_pred)
    overall_coverage = np.mean(
        (all_y_actual >= all_y_pred - 1.96 * all_y_std) &
        (all_y_actual <= all_y_pred + 1.96 * all_y_std)
    ) * 100
    slope = np.polyfit(all_y_actual, all_y_pred, 1)[0]
    
    print(f"\nOverall: R2={overall_r2:.4f}, Slope={slope:.3f}, Coverage={overall_coverage:.1f}%")
    
    # --- Plot ---
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Bayesian Ridge Regression: 5-Fold CV with 95% Credible Intervals",
                 fontsize=16, fontweight='bold', y=0.98)
    axes_flat = axes.flatten()
    
    min_val = y.min() - 3
    max_val = y.max() + 3
    
    for fold in range(5):
        ax = axes_flat[fold]
        fd = fold_data[fold]
        
        # Sort by actual value for clean error bar plotting
        sort_idx = np.argsort(fd['y_val'])
        yv = fd['y_val'][sort_idx]
        yp = fd['y_pred'][sort_idx]
        yl = fd['y_lower'][sort_idx]
        yu = fd['y_upper'][sort_idx]
        
        # Error bars (95% CI)
        ax.vlines(yv, yl, yu, color='lightblue', alpha=0.6, linewidth=2, label='95% CI')
        ax.scatter(yv, yp, color='dodgerblue', edgecolor='k', s=40, zorder=5, label='Prediction')
        ax.scatter(yv, yv, color='red', marker='x', s=30, zorder=6, label='Actual')
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1, alpha=0.5)
        
        ax.set_title(f"Fold {fold+1} (R2: {fd['r2']:.3f}, Cov: {fd['coverage']:.0f}%)",
                     fontsize=12, fontweight='bold')
        ax.set_xlabel("Actual Weight (kg)")
        ax.set_ylabel("Predicted Weight (kg)")
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])
        ax.legend(fontsize=8, loc='upper left')
    
    # Overall aggregated
    ax = axes_flat[5]
    sort_idx = np.argsort(all_y_actual)
    ya_s = all_y_actual[sort_idx]
    yp_s = all_y_pred[sort_idx]
    ys_s = all_y_std[sort_idx]
    
    ax.vlines(ya_s, yp_s - 1.96*ys_s, yp_s + 1.96*ys_s,
              color='lightgreen', alpha=0.5, linewidth=2, label='95% CI')
    ax.scatter(ya_s, yp_s, color='darkgreen', edgecolor='k', s=40, zorder=5, label='Prediction')
    ax.scatter(ya_s, ya_s, color='red', marker='x', s=30, zorder=6, label='Actual')
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1, alpha=0.5)
    
    ax.set_title(f"Overall (R2: {overall_r2:.3f}, Slope: {slope:.2f}, Cov: {overall_coverage:.0f}%)",
                 fontsize=12, fontweight='bold', color='darkgreen')
    ax.set_xlabel("Actual Weight (kg)")
    ax.set_ylabel("Predicted Weight (kg)")
    ax.set_xlim([min_val, max_val])
    ax.set_ylim([min_val, max_val])
    ax.legend(fontsize=8, loc='upper left')
    
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "bayesian_ridge_kfold.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"\nPlot saved to {output_plot}")

if __name__ == "__main__":
    main()
