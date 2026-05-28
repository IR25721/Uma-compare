import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    df = pd.read_csv(input_csv)
    # We only need Hip, Height, and Mean-Weight
    df_clean = df.dropna(subset=["Hip", "Height", "Mean-Weight"]).copy()
    
    y = df_clean["Mean-Weight"]
    
    # ULTIMATE MINIMALIST FEATURES
    X = df_clean[["Hip", "Height"]]
    
    rf = RandomForestRegressor(random_state=42)
    
    param_grid = {
        'n_estimators': [100, 300],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': [1.0] # Only 2 features, so 1.0 is best
    }
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    print("Starting Grid Search CV for Minimalist Model (Hip & Height ONLY)...")
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=kf,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X, y)
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # Final robust CV score
    y_pred_cv = cross_val_predict(best_model, X, y, cv=kf)
    final_cv_r2 = r2_score(y, y_pred_cv)
    
    print("\n--- Minimalist Model Results ---")
    print("Features used: Hip, Height (Aptitudes removed)")
    print(f"Final Validated CV R2: {final_cv_r2:.4f}")
    print("Best Parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
        
    # Visualize
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(10, 8))
    
    plt.scatter(y, y_pred_cv, alpha=0.7, color='indigo', edgecolor='k')
    
    min_val = min(y.min(), y_pred_cv.min()) - 1
    max_val = max(y.max(), y_pred_cv.max()) + 1
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    z = np.polyfit(y, y_pred_cv, 1)
    p = np.poly1d(z)
    plt.plot(y, p(y), "g-", alpha=0.6, label='Actual Trend')
    
    plt.title(f"Minimalist RF (Hip & Height only) - CV R2: {final_cv_r2:.3f}", fontsize=16, fontweight='bold')
    plt.xlabel("Actual Mean-Weight (kg)", fontsize=12)
    plt.ylabel("Predicted Mean-Weight (kg)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    output_plot = os.path.join(base_dir, "plots", "minimalist_rf_predictions.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    
    print(f"\nPlot saved to {output_plot}")

if __name__ == "__main__":
    main()
