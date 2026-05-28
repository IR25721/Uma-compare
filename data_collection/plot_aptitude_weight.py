import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    df = pd.read_csv(input_csv)
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    df_clean = df.dropna(subset=aptitudes + ["Mean-Weight"]).copy()
    
    # We will use boxplots so we don't strictly need to map to numeric for the plot, 
    # but we need it for calculating the Pearson correlation.
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    for apt in aptitudes:
        df_clean[apt + "_num"] = df_clean[apt].map(aptitude_map)
        
    # Calculate correlations
    corr_results = {}
    for apt in aptitudes:
        corr = df_clean[apt + "_num"].corr(df_clean["Mean-Weight"])
        corr_results[apt] = corr
        
    print("--- Correlation between Aptitude and Mean-Weight ---")
    for apt, corr in sorted(corr_results.items(), key=lambda item: item[1], reverse=True):
        print(f"{apt:8s}: {corr:+.4f}")
        
    # Create plots
    # We'll do a 2x3 grid of boxplots for the 6 aptitudes
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Relationship between Aptitudes and Mean-Weight (Pure English)", fontsize=16, fontweight='bold', y=0.98)
    
    axes = axes.flatten()
    
    # Sort order for x-axis so it goes from A down to G
    order = ["A", "B", "C", "D", "E", "F", "G"]
    
    for i, apt in enumerate(aptitudes):
        ax = axes[i]
        
        # Use simple matplotlib boxplot by grouping data
        data_to_plot = []
        labels = []
        for rank in order:
            group = df_clean[df_clean[apt] == rank]["Mean-Weight"].dropna()
            if len(group) > 0:
                data_to_plot.append(group.values)
                labels.append(rank)
                
        if data_to_plot:
            ax.boxplot(data_to_plot, tick_labels=labels, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', color='black'),
                       medianprops=dict(color='red', linewidth=2))
            
        ax.set_title(f"{apt} Aptitude (Corr: {corr_results[apt]:.2f})", fontsize=13, fontweight='bold')
        ax.set_xlabel("Rank (A is highest)")
        ax.set_ylabel("Mean-Weight (kg)")
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "aptitude_weight_relationship.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    
    print(f"\nPlot saved to {output_plot}")

if __name__ == "__main__":
    main()
