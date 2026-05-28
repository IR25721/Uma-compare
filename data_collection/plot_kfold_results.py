import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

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
        
    y = df_clean["Mean-Weight"]
    
    # Best features (Hip, Height, Aptitudes)
    best_features = ["Hip", "Height"] + aptitudes
    X = df_clean[best_features]
    
    # Best Tuned Random Forest
    rf = RandomForestRegressor(
        max_depth=7,
        max_features=1.0,
        min_samples_leaf=2,
        min_samples_split=10,
        n_estimators=100,
        random_state=42
    )
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Setup plot (2 rows, 3 columns to fit 5 folds)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("5-Fold CV: Individual Fold Predictions (Random Forest)", fontsize=18, fontweight='bold', y=0.98)
    axes = axes.flatten()
    
    min_val = y.min() - 1
    max_val = y.max() + 1
    
    overall_y_actual = []
    overall_y_pred = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(df_clean)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Train and Predict
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_val)
        
        overall_y_actual.extend(y_val)
        overall_y_pred.extend(y_pred)
        
        fold_r2 = r2_score(y_val, y_pred)
        
        # Plot this fold
        ax = axes[fold]
        ax.scatter(y_val, y_pred, color='dodgerblue', alpha=0.7, edgecolor='k')
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        # Trendline for this fold
        z = np.polyfit(y_val, y_pred, 1)
        p = np.poly1d(z)
        ax.plot(y_val, p(y_val), "g-", alpha=0.6, label='Actual Trend')
        
        ax.set_title(f"Fold {fold + 1} (R2: {fold_r2:.3f})", fontsize=14, fontweight='bold')
        ax.set_xlabel("Actual Weight (kg)")
        ax.set_ylabel("Predicted Weight (kg)")
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])
        ax.legend(loc="upper left")
        
    # The 6th subplot will show the overall aggregated result
    ax = axes[5]
    overall_r2 = r2_score(overall_y_actual, overall_y_pred)
    ax.scatter(overall_y_actual, overall_y_pred, color='purple', alpha=0.7, edgecolor='k')
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    z = np.polyfit(overall_y_actual, overall_y_pred, 1)
    p = np.poly1d(z)
    ax.plot(overall_y_actual, p(overall_y_actual), "g-", alpha=0.6, label='Actual Trend')
    ax.set_title(f"Overall Aggregated (R2: {overall_r2:.3f})", fontsize=14, fontweight='bold', color='purple')
    ax.set_xlabel("Actual Weight (kg)")
    ax.set_ylabel("Predicted Weight (kg)")
    ax.set_xlim([min_val, max_val])
    ax.set_ylim([min_val, max_val])
    ax.legend(loc="upper left")
        
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "kfold_fold_by_fold_predictions.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    
    print(f"Plot saved to {output_plot}")

if __name__ == "__main__":
    main()
