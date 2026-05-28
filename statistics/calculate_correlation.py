import csv
import math
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv_path = os.path.join(base_dir, "data", "bust_size_with_split_weights.csv")

def calculate_correlation():
    if not os.path.exists(input_csv_path):
        print(f"File not found: {input_csv_path}")
        return

    busts = []
    weights = []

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
            except ValueError:
                continue

    n = len(busts)
    if n < 2:
        print("Not enough data to calculate correlation.")
        return

    print(f"Data points: {n}")

    # Calculate means
    mean_b = sum(busts) / n
    mean_w = sum(weights) / n

    # Calculate covariance and variances
    numerator = sum((xi - mean_b) * (yi - mean_w) for xi, yi in zip(busts, weights))
    sum_sq_diff_b = sum((xi - mean_b) ** 2 for xi in busts)
    sum_sq_diff_w = sum((yi - mean_w) ** 2 for yi in weights)

    denominator = math.sqrt(sum_sq_diff_b * sum_sq_diff_w)

    if denominator == 0:
        print("Denominator is zero, cannot calculate correlation.")
        return

    r = numerator / denominator
    r_squared = r ** 2

    print(f"Correlation coefficient (r): {r:.4f}")
    print(f"Coefficient of determination (R^2): {r_squared:.4f}")

if __name__ == "__main__":
    calculate_correlation()
