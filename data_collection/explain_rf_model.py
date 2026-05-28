import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import export_text
from sklearn.inspection import PartialDependenceDisplay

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
    feature_names = ["Hip", "Height"] + aptitudes
    X = df_clean[feature_names].values
    
    # Train the tuned model on full data
    rf = RandomForestRegressor(
        max_depth=7, max_features=1.0, min_samples_leaf=2,
        min_samples_split=10, n_estimators=100, random_state=42
    )
    rf.fit(X, y)
    
    # ===== 1. Model Parameters =====
    print("=" * 60)
    print("RF (tuned) Model Specification")
    print("=" * 60)
    print(f"  Algorithm:         Random Forest Regressor")
    print(f"  n_estimators:      {rf.n_estimators} (100 independent decision trees)")
    print(f"  max_depth:         {rf.max_depth}")
    print(f"  min_samples_split: {rf.min_samples_split}")
    print(f"  min_samples_leaf:  {rf.min_samples_leaf}")
    print(f"  max_features:      {rf.max_features}")
    print(f"  Features ({len(feature_names)}):     {feature_names}")
    print(f"  Training samples:  {len(y)}")
    
    # ===== 2. Feature Importances =====
    importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
    print(f"\n{'='*60}")
    print("Feature Importances (MDI: Mean Decrease in Impurity)")
    print("=" * 60)
    for feat, imp in importances.items():
        bar = "#" * int(imp * 100)
        print(f"  {feat:8s}: {imp:.4f}  {bar}")
    
    # ===== 3. Representative Tree (tree #0) =====
    print(f"\n{'='*60}")
    print("Representative Tree (#0 of 100) - Text Structure")
    print("=" * 60)
    tree_text = export_text(rf.estimators_[0], feature_names=feature_names, max_depth=4)
    print(tree_text)
    
    # ===== 4. Linear Approximation =====
    # Fit a linear model to approximate the RF's behavior
    from sklearn.linear_model import LinearRegression
    lr = LinearRegression()
    y_rf_pred = rf.predict(X)
    lr.fit(X, y_rf_pred)
    
    print(f"{'='*60}")
    print("Linear Approximation of RF (tuned)")
    print("  Weight ~ intercept + Sum(coef_i * feature_i)")
    print("=" * 60)
    print(f"  Intercept: {lr.intercept_:.2f}")
    for feat, coef in zip(feature_names, lr.coef_):
        print(f"  {feat:8s}: {coef:+.4f}")
    print(f"\n  Approximation R2 (how well linear fits RF): {lr.score(X, y_rf_pred):.4f}")
    
    # ===== 5. Plots =====
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 5a. Feature Importance Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("RF (tuned) Model Internals", fontsize=16, fontweight='bold')
    
    colors = ['#e74c3c' if imp > 0.1 else '#3498db' for imp in importances.values]
    axes[0].barh(importances.index[::-1], importances.values[::-1], color=colors[::-1], edgecolor='black')
    axes[0].set_xlabel("Importance (MDI)")
    axes[0].set_title("Feature Importances", fontweight='bold')
    
    # 5b. Partial Dependence for Hip and Height
    PartialDependenceDisplay.from_estimator(
        rf, pd.DataFrame(X, columns=feature_names),
        features=["Hip", "Height"], ax=axes[1],
        line_kw={"color": "red", "linewidth": 2}
    )
    axes[1].set_title("Partial Dependence (Hip & Height)", fontweight='bold')
    
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "rf_tuned_model_internals.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"\nPlot saved to {output_plot}")

if __name__ == "__main__":
    main()
