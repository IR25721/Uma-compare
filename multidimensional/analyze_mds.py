
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")
output_plot = os.path.join(base_dir, "plots", "mds_plot.png")

def analyze_mds():
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return

    # Load data
    df = pd.read_csv(input_csv)
    
    # Remove BaseName
    if "BaseName" in df.columns:
        df = df.drop(columns=["BaseName"])
    
    # Encode Aptitudes
    aptitude_map = {
        "S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1
    }
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    for apt in aptitudes:
        df[apt] = df[apt].map(aptitude_map)

    # Features for MDS
    # Include all relevant traits
    body_metrics = ["Height", "Bust", "Waist", "Hip", "Mean-Weight"]
    features = body_metrics + aptitudes
    
    # Clean Data
    df_clean = df.dropna(subset=features).copy()
    print(f"Data points: {len(df_clean)}")

    X = df_clean[features].values
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # MDS
    print("Running MDS... (This may take a moment)")
    mds = MDS(n_components=2, random_state=42, normalized_stress='auto')
    X_mds = mds.fit_transform(X_scaled)
    
    # Plot
    plt.figure(figsize=(12, 10))
    
    # Color by Dirt Aptitude to see clustering
    sc = plt.scatter(X_mds[:, 0], X_mds[:, 1], c=df_clean["Dirt"], cmap="viridis", alpha=0.7)
    plt.colorbar(sc, label='Dirt Aptitude (High=Yellow, Low=Purple)')
    
    # Annotate specific characters
    key_chars = [
        "オグリキャップ", "ハルウララ", "ヒシアケボノ", "ヴィブロス", 
        "コパノリッキー", "サイレンススズカ", "ライスシャワー",
        "スマートファルコン", "キタサンブラック"
    ]
    
    # Also annotate outliers (top/bottom weight deviations from earlier analysis) if present
    
    # Font support for Japanese might be tricky. 
    # If standard font fails, we might see boxes. 
    # Trying to use a default sans-serif, often works if system has fonts.
    # Alternatively, use English names if available (not available here).
    # We will try to annotate anyway.
    
    import matplotlib.font_manager as fm
    # Try to find a Japanese font
    jp_font = None
    for f in fm.fontManager.ttflist:
        if "Meiryo" in f.name or "Gothic" in f.name or "Yu Gothic" in f.name:
            jp_font = f.name
            break
            
    if jp_font:
        plt.rcParams['font.family'] = jp_font
        print(f"Using font: {jp_font}")
    else:
        print("Japanese font not found, annotations might be tofu.")

    for i, name in enumerate(df_clean["Name"]):
        if name in key_chars:
            plt.annotate(name, (X_mds[i, 0], X_mds[i, 1]), fontsize=9, fontweight='bold', color='red')
        elif i % 10 == 0: # Annotate some random others to fill map
            plt.annotate(name, (X_mds[i, 0], X_mds[i, 1]), fontsize=7, alpha=0.5)

    plt.title("Uma Musume MDS Map (Similarity Analysis)")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_plot)
    print(f"MDS plot saved to {output_plot}")
    
    # Calculate Stress
    print(f"Stress: {mds.stress_:.4f}")

if __name__ == "__main__":
    analyze_mds()
