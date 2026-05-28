import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score

def quantile_rf_predict(rf_model, X, lower_q=0.025, upper_q=0.975):
    """Quantile Regression Forest: extract quantiles from individual tree predictions."""
    all_preds = np.array([tree.predict(X) for tree in rf_model.estimators_])
    # all_preds shape: (n_trees, n_samples)
    y_pred = np.mean(all_preds, axis=0)
    y_lower = np.percentile(all_preds, lower_q * 100, axis=0)
    y_upper = np.percentile(all_preds, upper_q * 100, axis=0)
    return y_pred, y_lower, y_upper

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
    
    # ===== Model 1: Quantile Regression Forest =====
    print("=" * 60)
    print("Model 1: Quantile Regression Forest")
    print("=" * 60)
    
    qrf_fold_data = []
    qrf_all_actual, qrf_all_pred, qrf_all_lower, qrf_all_upper = [], [], [], []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        rf = RandomForestRegressor(
            n_estimators=500, max_depth=7, min_samples_leaf=2,
            min_samples_split=10, max_features=1.0, random_state=42
        )
        rf.fit(X_train, y_train)
        y_pred, y_lower, y_upper = quantile_rf_predict(rf, X_val)
        
        r2 = r2_score(y_val, y_pred)
        ci_width = np.mean(y_upper - y_lower)
        coverage = np.mean((y_val >= y_lower) & (y_val <= y_upper)) * 100
        
        qrf_fold_data.append({
            'y_val': y_val, 'y_pred': y_pred,
            'y_lower': y_lower, 'y_upper': y_upper,
            'r2': r2, 'ci_width': ci_width, 'coverage': coverage
        })
        qrf_all_actual.extend(y_val)
        qrf_all_pred.extend(y_pred)
        qrf_all_lower.extend(y_lower)
        qrf_all_upper.extend(y_upper)
        
        print(f"  Fold {fold+1}: R2={r2:.4f}, CI width={ci_width:.2f}kg, Coverage={coverage:.1f}%")
    
    qrf_all_actual = np.array(qrf_all_actual)
    qrf_all_pred = np.array(qrf_all_pred)
    qrf_all_lower = np.array(qrf_all_lower)
    qrf_all_upper = np.array(qrf_all_upper)
    qrf_r2 = r2_score(qrf_all_actual, qrf_all_pred)
    qrf_slope = np.polyfit(qrf_all_actual, qrf_all_pred, 1)[0]
    qrf_cov = np.mean((qrf_all_actual >= qrf_all_lower) & (qrf_all_actual <= qrf_all_upper)) * 100
    qrf_ci = np.mean(qrf_all_upper - qrf_all_lower)
    print(f"  Overall: R2={qrf_r2:.4f}, Slope={qrf_slope:.3f}, CI={qrf_ci:.2f}kg, Coverage={qrf_cov:.1f}%")
    
    # ===== Model 2: Quantile Gradient Boosting =====
    print()
    print("=" * 60)
    print("Model 2: Quantile Gradient Boosting")
    print("=" * 60)
    
    qgb_fold_data = []
    qgb_all_actual, qgb_all_pred, qgb_all_lower, qgb_all_upper = [], [], [], []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Median model
        gb_med = GradientBoostingRegressor(
            loss='squared_error', n_estimators=300, max_depth=3,
            min_samples_leaf=4, learning_rate=0.05, random_state=42
        )
        gb_med.fit(X_train, y_train)
        y_pred = gb_med.predict(X_val)
        
        # Lower quantile (2.5%)
        gb_low = GradientBoostingRegressor(
            loss='quantile', alpha=0.025, n_estimators=300, max_depth=3,
            min_samples_leaf=4, learning_rate=0.05, random_state=42
        )
        gb_low.fit(X_train, y_train)
        y_lower = gb_low.predict(X_val)
        
        # Upper quantile (97.5%)
        gb_up = GradientBoostingRegressor(
            loss='quantile', alpha=0.975, n_estimators=300, max_depth=3,
            min_samples_leaf=4, learning_rate=0.05, random_state=42
        )
        gb_up.fit(X_train, y_train)
        y_upper = gb_up.predict(X_val)
        
        r2 = r2_score(y_val, y_pred)
        ci_width = np.mean(y_upper - y_lower)
        coverage = np.mean((y_val >= y_lower) & (y_val <= y_upper)) * 100
        
        qgb_fold_data.append({
            'y_val': y_val, 'y_pred': y_pred,
            'y_lower': y_lower, 'y_upper': y_upper,
            'r2': r2, 'ci_width': ci_width, 'coverage': coverage
        })
        qgb_all_actual.extend(y_val)
        qgb_all_pred.extend(y_pred)
        qgb_all_lower.extend(y_lower)
        qgb_all_upper.extend(y_upper)
        
        print(f"  Fold {fold+1}: R2={r2:.4f}, CI width={ci_width:.2f}kg, Coverage={coverage:.1f}%")
    
    qgb_all_actual = np.array(qgb_all_actual)
    qgb_all_pred = np.array(qgb_all_pred)
    qgb_all_lower = np.array(qgb_all_lower)
    qgb_all_upper = np.array(qgb_all_upper)
    qgb_r2 = r2_score(qgb_all_actual, qgb_all_pred)
    qgb_slope = np.polyfit(qgb_all_actual, qgb_all_pred, 1)[0]
    qgb_cov = np.mean((qgb_all_actual >= qgb_all_lower) & (qgb_all_actual <= qgb_all_upper)) * 100
    qgb_ci = np.mean(qgb_all_upper - qgb_all_lower)
    print(f"  Overall: R2={qgb_r2:.4f}, Slope={qgb_slope:.3f}, CI={qgb_ci:.2f}kg, Coverage={qgb_cov:.1f}%")
    
    # ===== Plotting =====
    min_val = y.min() - 3
    max_val = y.max() + 3
    
    def plot_model(fold_data, all_actual, all_pred, all_lower, all_upper,
                   overall_r2, overall_slope, overall_cov, title, color, filename):
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, axes = plt.subplots(2, 3, figsize=(18, 11))
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
        axes_flat = axes.flatten()
        
        for fold in range(5):
            ax = axes_flat[fold]
            fd = fold_data[fold]
            sort_idx = np.argsort(fd['y_val'])
            yv = fd['y_val'][sort_idx]
            yp = fd['y_pred'][sort_idx]
            yl = fd['y_lower'][sort_idx]
            yu = fd['y_upper'][sort_idx]
            
            ax.fill_between(yv, yl, yu, alpha=0.2, color=color, label='95% PI')
            ax.vlines(yv, yl, yu, color=color, alpha=0.4, linewidth=1.5)
            ax.scatter(yv, yp, color=color, edgecolor='k', s=40, zorder=5, label='Prediction')
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1.5, alpha=0.5)
            
            sl = np.polyfit(yv, yp, 1)[0]
            ax.set_title(f"Fold {fold+1} (R2:{fd['r2']:.3f}, CI:{fd['ci_width']:.1f}kg, Cov:{fd['coverage']:.0f}%)",
                         fontsize=10, fontweight='bold')
            ax.set_xlabel("Actual Weight (kg)")
            ax.set_ylabel("Predicted Weight (kg)")
            ax.set_xlim([min_val, max_val])
            ax.set_ylim([min_val, max_val])
            ax.legend(fontsize=7, loc='upper left')
        
        # Overall
        ax = axes_flat[5]
        sort_idx = np.argsort(all_actual)
        ya_s = all_actual[sort_idx]
        yp_s = all_pred[sort_idx]
        yl_s = all_lower[sort_idx]
        yu_s = all_upper[sort_idx]
        
        ax.fill_between(ya_s, yl_s, yu_s, alpha=0.2, color='green', label='95% PI')
        ax.vlines(ya_s, yl_s, yu_s, color='green', alpha=0.4, linewidth=1.5)
        ax.scatter(ya_s, yp_s, color='darkgreen', edgecolor='k', s=40, zorder=5, label='Prediction')
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1.5, alpha=0.5)
        
        ax.set_title(f"Overall (R2:{overall_r2:.3f}, Slope:{overall_slope:.2f}, Cov:{overall_cov:.0f}%)",
                     fontsize=10, fontweight='bold', color='darkgreen')
        ax.set_xlabel("Actual Weight (kg)")
        ax.set_ylabel("Predicted Weight (kg)")
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])
        ax.legend(fontsize=7, loc='upper left')
        
        plt.tight_layout()
        output = os.path.join(base_dir, "plots", filename)
        plt.savefig(output, dpi=150)
        plt.close()
        print(f"  Plot saved to {output}")
    
    print()
    plot_model(qrf_fold_data, qrf_all_actual, qrf_all_pred, qrf_all_lower, qrf_all_upper,
               qrf_r2, qrf_slope, qrf_cov,
               "Quantile Regression Forest: 95% Prediction Intervals", 'dodgerblue',
               'quantile_rf_kfold.png')
    
    plot_model(qgb_fold_data, qgb_all_actual, qgb_all_pred, qgb_all_lower, qgb_all_upper,
               qgb_r2, qgb_slope, qgb_cov,
               "Quantile Gradient Boosting: 95% Prediction Intervals", 'coral',
               'quantile_gb_kfold.png')

if __name__ == "__main__":
    main()
