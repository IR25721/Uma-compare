import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    df = pd.read_csv(input_csv)
    df_clean = df.dropna(subset=["Hip"]).copy()
    
    hips = df_clean["Hip"]
    
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle("Detailed Analysis of Hip Distribution (Pure English)", fontsize=16, fontweight='bold', y=0.96)
    
    # Top plot: Fine-grained Histogram
    bins = np.arange(hips.min()-0.5, hips.max()+1.5, 1)
    ax1.hist(hips, bins=bins, color='purple', alpha=0.6, edgecolor='black')
    ax1.set_title("Histogram with 1-cm Bins", fontsize=14)
    ax1.set_xlabel("Hip (cm)")
    ax1.set_ylabel("Count")
    ax1.set_xticks(np.arange(hips.min(), hips.max()+1, 2))
    
    # Bottom plot: Exact Value Counts (Bar chart to show preference for specific numbers)
    value_counts = hips.value_counts().sort_index()
    ax2.bar(value_counts.index, value_counts.values, color='teal', edgecolor='black')
    ax2.set_title("Exact Value Counts (Check for human preference/periodicity)", fontsize=14)
    ax2.set_xlabel("Hip (cm)")
    ax2.set_ylabel("Frequency")
    ax2.set_xticks(value_counts.index)
    ax2.tick_params(axis='x', rotation=45)
    
    # Annotate top 5 values
    top_5 = value_counts.nlargest(5)
    for val, count in top_5.items():
        ax2.annotate(f"{count}", xy=(val, count), xytext=(0, 3), 
                     textcoords="offset points", ha='center', va='bottom', fontweight='bold', color='red')
        
    plt.tight_layout()
    output_plot = os.path.join(base_dir, "plots", "hip_distribution_detailed.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"Plot saved to {output_plot}")
    
    print("--- Top 10 Most Frequent Hip Values ---")
    print(value_counts.nlargest(10))

if __name__ == "__main__":
    main()
