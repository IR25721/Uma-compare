import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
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
    
    rf = RandomForestRegressor(
        max_depth=7, max_features=1.0, min_samples_leaf=2,
        min_samples_split=10, n_estimators=100, random_state=42
    )
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Collect raw and calibrated predictions per fold
    raw_preds = np.zeros_like(y)
    cal_preds = np.zeros_like(y)
    fold_results_raw = []
    fold_results_cal = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Train RF
        rf.fit(X_train, y_train)
        y_pred_raw = rf.predict(X_val)
        
        # Calibration: fit a linear model on training set predictions
        y_pred_train = rf.predict(X_train)
        calibrator = LinearRegression()
        calibrator.fit(y_pred_train.reshape(-1, 1), y_train)
        y_pred_cal = calibrator.predict(y_pred_raw.reshape(-1, 1))
        
        raw_preds[val_idx] = y_pred_raw
        cal_preds[val_idx] = y_pred_cal
        
        fold_results_raw.append((y_val, y_pred_raw, r2_score(y_val, y_pred_raw)))
        fold_results_cal.append((y_val, y_pred_cal, r2_score(y_val, y_pred_cal)))
    
    # Report slopes
    slope_raw = np.polyfit(y, raw_preds, 1)[0]
    slope_cal = np.polyfit(y, cal_preds, 1)[0]
    r2_raw = r2_score(y, raw_preds)
    r2_cal = r2_score(y, cal_preds)
    
    print(f"--- Before Calibration ---")
    print(f"  Trendline slope: {slope_raw:.3f} (ideal: 1.000)")
    print(f"  Overall CV R2:   {r2_raw:.4f}")
    print(f"--- After Calibration ---")
    print(f"  Trendline slope: {slope_cal:.3f} (ideal: 1.000)")
    print(f"  Overall CV R2:   {r2_cal:.4f}")
    
    # Plot: Before vs After (2 rows x 3 cols for each)
    min_val = y.min() - 1
    max_val = y.max() + 1
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("5-Fold CV: Before Calibration (Raw RF Predictions)", fontsize=16, fontweight='bold', y=0.98)
    axes_flat = axes.flatten()
    
    for fold in range(5):
        ax = axes_flat[fold]
        yv, yp, r2 = fold_results_raw[fold]
        ax.scatter(yv, yp, color='dodgerblue', alpha=0.7, edgecolor='k')
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        z = np.polyfit(yv, yp, 1)
        p = np.poly1d(z)
        ax.plot(sorted(yv), p(sorted(yv)), "g-", alpha=0.6)
        ax.set_title(f"Fold {fold+1} (R2: {r2:.3f}, slope: {z[0]:.2f})", fontsize=12, fontweight='bold')
        ax.set_xlabel("Actual (kg)")
        ax.set_ylabel("Predicted (kg)")
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])
    
    ax = axes_flat[5]
    ax.scatter(y, raw_preds, color='purple', alpha=0.7, edgecolor='k')
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    z = np.polyfit(y, raw_preds, 1)
    p = np.poly1d(z)
    ax.plot(sorted(y), p(sorted(y)), "g-", alpha=0.6)
    ax.set_title(f"Overall Raw (R2: {r2_raw:.3f}, slope: {slope_raw:.2f})", fontsize=12, fontweight='bold', color='purple')
    ax.set_xlabel("Actual (kg)")
    ax.set_ylabel("Predicted (kg)")
    ax.set_xlim([min_val, max_val])
    ax.set_ylim([min_val, max_val])
    
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "plots", "kfold_before_calibration.png"), dpi=150)
    plt.close()
    
    # After calibration
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("5-Fold CV: After Calibration (Corrected Predictions)", fontsize=16, fontweight='bold', y=0.98)
    axes_flat = axes.flatten()
    
    for fold in range(5):
        ax = axes_flat[fold]
        yv, yp, r2 = fold_results_cal[fold]
        ax.scatter(yv, yp, color='coral', alpha=0.7, edgecolor='k')
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        z = np.polyfit(yv, yp, 1)
        p = np.poly1d(z)
        ax.plot(sorted(yv), p(sorted(yv)), "g-", alpha=0.6)
        ax.set_title(f"Fold {fold+1} (R2: {r2:.3f}, slope: {z[0]:.2f})", fontsize=12, fontweight='bold')
        ax.set_xlabel("Actual (kg)")
        ax.set_ylabel("Predicted (kg)")
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])
    
    ax = axes_flat[5]
    ax.scatter(y, cal_preds, color='darkgreen', alpha=0.7, edgecolor='k')
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    z = np.polyfit(y, cal_preds, 1)
    p = np.poly1d(z)
    ax.plot(sorted(y), p(sorted(y)), "g-", alpha=0.6)
    ax.set_title(f"Overall Calibrated (R2: {r2_cal:.3f}, slope: {slope_cal:.2f})", fontsize=12, fontweight='bold', color='darkgreen')
    ax.set_xlabel("Actual (kg)")
    ax.set_ylabel("Predicted (kg)")
    ax.set_xlim([min_val, max_val])
    ax.set_ylim([min_val, max_val])
    
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "plots", "kfold_after_calibration.png"), dpi=150)
    plt.close()
    
    print("\nPlots saved.")

if __name__ == "__main__":
    main()
