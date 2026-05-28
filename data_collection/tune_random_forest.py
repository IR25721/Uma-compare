import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GridSearchCV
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
    
    # Best features discovered during our feature engineering
    # Hip, Height, and ordinal aptitudes (Waist and Bust removed)
    best_features = ["Hip", "Height"] + aptitudes
    X = df_clean[best_features]
    
    # 1. Hyperparameter Tuning setup
    rf = RandomForestRegressor(random_state=42)
    
    # Parameter grid designed for a small dataset (n=118) to prevent overfitting
    param_grid = {
        'n_estimators': [100, 300, 500],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', 1.0] # 1.0 means all features
    }
    
    kf = KFold(n_splits=8, shuffle=True, random_state=42)
    
    # GridSearchCV
    print("Starting Grid Search CV...")
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=kf,
        scoring='r2',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X, y)
    
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print("\n--- Hyperparameter Tuning Results ---")
    print(f"Best CV R2 Score: {best_score:.4f}")
    print("Best Parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
        
    # 2. Evaluate the best model properly (using cross_val_predict to plot)
    from sklearn.model_selection import cross_val_predict
    y_pred_cv = cross_val_predict(best_model, X, y, cv=kf)
    final_cv_r2 = r2_score(y, y_pred_cv)
    
    print(f"\nFinal Validated CV R2 (using best params): {final_cv_r2:.4f}")
    
    # 3. Visualize the predictions of the tuned model
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(10, 8))
    
    plt.scatter(y, y_pred_cv, alpha=0.7, color='dodgerblue', edgecolor='k')
    
    # Perfect prediction line
    min_val = min(y.min(), y_pred_cv.min()) - 1
    max_val = max(y.max(), y_pred_cv.max()) + 1
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    # Trendline
    z = np.polyfit(y, y_pred_cv, 1)
    p = np.poly1d(z)
    plt.plot(y, p(y), "g-", alpha=0.6, label='Actual Trend')
    
    plt.title(f"Tuned Random Forest Predictions (CV R2 = {final_cv_r2:.3f})", fontsize=16, fontweight='bold')
    plt.xlabel("Actual Mean-Weight (kg)", fontsize=12)
    plt.ylabel("Predicted Mean-Weight (kg)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    output_plot = os.path.join(base_dir, "plots", "tuned_rf_predictions.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    
    print(f"\nPrediction scatter plot saved to {output_plot}")

if __name__ == "__main__":
    main()
