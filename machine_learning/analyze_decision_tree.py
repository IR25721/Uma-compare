
import pandas as pd
import numpy as np
import os
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.metrics import r2_score

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
rules_output = os.path.join(base_dir, "data", "decision_tree_rules.txt")

def analyze_decision_tree():
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return

    # Load data
    df = pd.read_csv(input_csv)
    
    # Remove BaseName if present
    if "BaseName" in df.columns:
        df = df.drop(columns=["BaseName"])
    
    # Encode Aptitudes (S=8...G=1)
    aptitude_map = {
        "S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1
    }
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    for apt in aptitudes:
        df[apt] = df[apt].map(aptitude_map)

    # Features and Target
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    target = "Mean-Weight"
    features = body_metrics + aptitudes
    
    # Drop missing values
    df_clean = df.dropna(subset=features + [target]).copy()
    
    X = df_clean[features].values
    y = df_clean[target].values
    
    # Decision Tree (Single tree for interpretability)
    # Depth=3 or 4 is good for human readability while capturing main rules
    tree = DecisionTreeRegressor(max_depth=4, random_state=42)
    tree.fit(X, y)
    
    # Metrics
    y_pred = tree.predict(X)
    r2 = r2_score(y, y_pred)
    
    print("\n--- Decision Tree (White-box) Analysis ---")
    print(f"Target: {target}")
    print(f"R-squared: {r2:.4f} (Depth=4)")
    
    # Export Rules
    rules = export_text(tree, feature_names=features)
    print("\n--- Extracted Rules (English) ---")
    print(rules)
    
    with open(rules_output, "w", encoding="utf-8") as f:
        f.write(rules)
    print(f"\nRules saved to {rules_output}")

if __name__ == "__main__":
    analyze_decision_tree()
