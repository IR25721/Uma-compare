import csv
import re
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv_path = os.path.join(base_dir, "data", "bust_size_with_weight.csv")
output_csv_path = os.path.join(base_dir, "data", "bust_size_with_split_weights.csv")

def split_weights():
    if not os.path.exists(input_csv_path):
        print(f"File not found: {input_csv_path}")
        return

    with open(input_csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    updated_rows = []
    
    for row in rows:
        weight_str = row.get("Horse Weight", "")
        
        # Default values
        min_w = ""
        max_w = ""
        mean_w = ""
        
        # Parse "490-514 (Avg: 505)"
        match = re.search(r"(\d+)-(\d+) \(Avg: (\d+)\)", weight_str)
        if match:
            min_w = match.group(1)
            max_w = match.group(2)
            mean_w = match.group(3)
        
        new_row = {
            "Name": row["Name"],
            "Bust": row["Bust"],
            "Min-Weight": min_w,
            "Max-Weight": max_w,
            "Mean-Weight": mean_w,
            "Netkeiba ID": row["Netkeiba ID"]
        }
        updated_rows.append(new_row)

    # Write to new CSV
    fieldnames = ["Name", "Bust", "Min-Weight", "Max-Weight", "Mean-Weight", "Netkeiba ID"]
    
    with open(output_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)
        
    print(f"Done! Saved to {output_csv_path}")

if __name__ == "__main__":
    split_weights()
