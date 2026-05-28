import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_distributions():
    # パス設定
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
    
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    
    # 日本語フォント設定
    import matplotlib.font_manager as fm
    jp_font = None
    for f in fm.fontManager.ttflist:
        if "Meiryo" in f.name or "Gothic" in f.name or "Yu Gothic" in f.name:
            jp_font = f.name
            break
    if jp_font:
        plt.rcParams['font.family'] = jp_font
        print(f"Using Japanese font: {jp_font}")
    else:
        print("Japanese font not found, text might be tofu.")
        
    # 1. 身体測定値の分布 (Physical Metrics)
    metrics = ["Height", "Bust", "Waist", "Hip", "Mean-Weight"]
    df_clean_metrics = df[metrics].dropna()
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("ウマ娘 身体測定値の分布 (Physical Metrics Distributions)", fontsize=16, fontweight='bold', y=0.98)
    
    axes = axes.flatten()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, col in enumerate(metrics):
        ax = axes[i]
        data = df_clean_metrics[col].values
        
        # Histogram
        ax.hist(data, bins=15, color=colors[i], alpha=0.7, edgecolor='black', density=True, label='Histogram')
        
        # KDE (Kernel Density Estimate) using scipy
        try:
            from scipy.stats import gaussian_kde
            kde = gaussian_kde(data)
            x_range = np.linspace(data.min() - (data.max()-data.min())*0.1, data.max() + (data.max()-data.min())*0.1, 100)
            ax.plot(x_range, kde(x_range), color='black', linewidth=1.5, linestyle='-', label='KDE')
        except Exception as e:
            print(f"KDE failed for {col}: {e}")
        
        # Mean line
        mean_val = data.mean()
        std_val = data.std()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.1f}')
        
        ax.set_title(f"{col} の分布", fontsize=13, fontweight='bold')
        ax.set_xlabel(f"{col} (N={len(data)})", fontsize=10)
        ax.set_ylabel("確率密度 (Density)", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(fontsize=8, loc='upper right')
        
        # Print basic stats in terminal
        print(f"[{col}] Mean: {mean_val:.2f}, Std: {std_val:.2f}, Min: {data.min()}, Max: {data.max()}")
        
    # Remove the 6th empty subplot
    fig.delaxes(axes[5])
    plt.tight_layout()
    output_phys = os.path.join(base_dir, "plots", "distribution_physical.png")
    plt.savefig(output_phys, dpi=150)
    plt.close()
    print(f"Physical distribution plot saved to {output_phys}")
    
    # 2. 適性ランクの分布 (Aptitudes)
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("ウマ娘 適性ランクの分布 (Aptitude Distributions)", fontsize=16, fontweight='bold', y=0.98)
    axes = axes.flatten()
    
    # Keep the ranks order
    rank_order = ["G", "F", "E", "D", "C", "B", "A", "S"]
    
    for i, col in enumerate(aptitudes):
        ax = axes[i]
        
        # Get count of each rank
        counts = df[col].value_counts().reindex(rank_order).fillna(0)
        
        ax.bar(counts.index, counts.values, color='#4bc0c0', alpha=0.8, edgecolor='black')
        ax.set_title(f"{col} 適性の分布", fontsize=13, fontweight='bold')
        ax.set_xlabel("適性ランク", fontsize=10)
        ax.set_ylabel("人数 (Count)", fontsize=10)
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)
        
        # Add labels on top of bars
        for x, y in enumerate(counts.values):
            if y > 0:
                ax.text(x, y + 0.5, int(y), ha='center', va='bottom', fontsize=9, fontweight='bold')
                
    plt.tight_layout()
    output_apt = os.path.join(base_dir, "plots", "distribution_aptitude.png")
    plt.savefig(output_apt, dpi=150)
    plt.close()
    print(f"Aptitude distribution plot saved to {output_apt}")

if __name__ == "__main__":
    plot_distributions()
