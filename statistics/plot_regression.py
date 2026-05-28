import csv
import matplotlib.pyplot as plt
import numpy as np
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv_path = os.path.join(base_dir, "data", "bust_size_with_split_weights.csv")
output_image_path = os.path.join(base_dir, "plots", "regression_plot.png")

def plot_regression():
    if not os.path.exists(input_csv_path):
        print(f"File not found: {input_csv_path}")
        return

    busts = []
    weights = []
    names = []

    with open(input_csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                b_str = row.get("Bust", "")
                w_str = row.get("Mean-Weight", "")
                
                if b_str and w_str:
                    b = float(b_str)
                    w = float(w_str)
                    busts.append(b)
                    weights.append(w)
                    names.append(row["Name"])
            except ValueError:
                continue

    if len(busts) < 2:
        print("Not enough data to plot.")
        return

    # Convert to numpy arrays
    x = np.array(weights)
    y = np.array(busts)

    # Linear regression (degree 1)
    slope, intercept = np.polyfit(x, y, 1)
    regression_line = slope * x + intercept

    # Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, alpha=0.6, edgecolors='w', label='Data Points')
    plt.plot(x, regression_line, color='red', label=f'Regression Line: y={slope:.4f}x + {intercept:.4f}')

    # Labels and Title
    # Use generic font or avoid Japanese characters if font not available, 
    # but try to assume standard system fonts or just use English labels for safety if unknown environment.
    # Given previous context was successfully using Japanese, I'll try to set a font property if possible,
    # but default generic sans-serif might fail for Japanese text in labels.
    # To be safe, I'll use English labels but unicode logic handles user names.
    # Actually, matplotlib default font often doesn't support CJK.
    # I'll use English labels for axes to avoid squares.
    plt.xlabel('Mean Horse Weight (kg)')
    plt.ylabel('Bust Size (cm)')
    plt.title(f'Correlation: Horse Weight vs Bust Size (n={len(x)})')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    # Save
    plt.savefig(output_image_path)
    print(f"Plot saved to {output_image_path}")

    # Optional: show correlation on plot
    correlation = np.corrcoef(x, y)[0, 1]
    print(f"Correlation: {correlation:.4f}")

if __name__ == "__main__":
    plot_regression()
