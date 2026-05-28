
import pandas as pd
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")

def analyze_pca():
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

    # Features for PCA
    # We include Body Metrics, Aptitudes, AND Mean-Weight to see how they interact
    body_metrics = ["Height", "Bust", "Waist", "Hip", "Mean-Weight"]
    features = body_metrics + aptitudes
    
    # Drop missing values
    df_clean = df.dropna(subset=features).copy()
    print(f"Data points: {len(df_clean)}")

    X = df_clean[features].values
    names = df_clean[features].columns

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X) # Mean=0, Std=1

    # PCA
    n_components = 6
    pca = PCA(n_components=n_components)
    pca.fit(X_scaled)

    # Output Results
    print("\n--- PCA Analysis Results ---")
    
    # Explained Variance
    print("\n[Explained Variance Ratio (Contribution Rate)]")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"PC{i+1}: {ratio:.4f} ({ratio*100:.2f}%) - Cumulative: {np.sum(pca.explained_variance_ratio_[:i+1])*100:.2f}%")

    # Loadings (Eigenvectors)
    print("\n[Component Loadings (Correlation with Original Features)]")
    # Rows: PCs, Cols: Features
    components = pca.components_
    
    for i in range(n_components):
        print(f"\nPC{i+1} (Explains {pca.explained_variance_ratio_[i]*100:.2f}%):")
        # Sort features by absolute loading for this component
        indices = np.argsort(np.abs(components[i]))[::-1]
        
        for idx in indices:
            loading = components[i][idx]
            # Only show significant loadings
            if abs(loading) > 0.2:
                print(f"  {names[idx]}: {loading:.4f}")

    # Interpretation hint
    print("\n[Interpretation Hints]")
    print("Positive Loading: Increases with the component.")
    print("Negative Loading: Decreases with the component.")
    print("Values close to 0: Little relationship.")

if __name__ == "__main__":
    analyze_pca()
