import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    df = pd.read_csv(input_csv)
    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()
    
    # Map aptitudes to numeric
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt] = df_clean[apt].map(aptitude_map)
        
    cols_to_correlate = body_metrics + aptitudes + ["Mean-Weight"]
    
    # Calculate correlation matrix
    corr_matrix = df_clean[cols_to_correlate].corr()
    
    # Extract Bust correlations
    bust_corr = corr_matrix["Bust"].sort_values(ascending=False)
    
    print("--- Correlation with Bust ---")
    print(bust_corr)
    
    # Get the feature with the highest absolute correlation (excluding Bust itself)
    best_feat = bust_corr.index[1] if bust_corr.index[1] != "Bust" else bust_corr.index[2]
    
    # Plot scatter of Bust vs the most correlated feature
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(8, 6))
    plt.scatter(df_clean[best_feat], df_clean["Bust"], alpha=0.7, color='coral', edgecolor='black')
    
    # Add trendline
    z = np.polyfit(df_clean[best_feat], df_clean["Bust"], 1)
    p = np.poly1d(z)
    plt.plot(df_clean[best_feat], p(df_clean[best_feat]), "r--", label=f"Trendline (Corr: {bust_corr[best_feat]:.2f})")
    
    plt.title(f"Bust vs {best_feat} (Highest Correlation)", fontsize=14, fontweight='bold')
    plt.xlabel(best_feat)
    plt.ylabel("Bust (cm)")
    plt.legend()
    plt.tight_layout()
    
    output_plot = os.path.join(base_dir, "plots", "bust_correlation.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"\nScatter plot saved to {output_plot}")

if __name__ == "__main__":
    main()
