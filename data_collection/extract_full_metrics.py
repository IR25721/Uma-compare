
import os
import pandas as pd
from bs4 import BeautifulSoup

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
files = {
    "Bust": r"スリーサイズ（バスト） _ U-tools（ウマ娘攻略ツール集）.html",
    "Waist": r"スリーサイズ（ウエスト） _ U-tools（ウマ娘攻略ツール集）.html",
    "Hip": r"スリーサイズ（ヒップ） _ U-tools（ウマ娘攻略ツール集）.html",
    "Height": r"ウマ娘の身長一覧 _ U-tools（ウマ娘攻略ツール集）.html"
}
csv_path = os.path.join(base_dir, "data", "bust_size_with_split_weights.csv")

def extract_data_from_html(filepath, metric_name):
    print(f"Extracting {metric_name} from {filepath}...")
    with open(filepath, "r", encoding="utf-8") as f:
        html_content = f.read()
    
    soup = BeautifulSoup(html_content, "html.parser")
    
    data = []
    # Find all character rows
    # The structure seems to be:
    # <div class="characterLinkRowCardCore_component_characterLinkRowCardCore__name__0eZp0">Name</div>
    # <span class="characterLinkRowCard_component_point__HsUZA">Value</span>
    
    # We can find all point spans, and then find the corresponding name (which should be in the same row container)
    # Alternatively, we can find the name divs and then find the value in the sibling div.
    
    # Let's try iterating over the rows if we can identify a row container.
    # From previous view_file, there is a class "characterLinkRowCardCore_component_characterLinkRowCardCore__button__H18zi" or similar acting as a container
    # But finding the name and value specifically by class might be safer if the structure varies slightly.
    
    # Let's find all name divs and value spans. They should appear in pairs in the same order.
    name_class = "characterLinkRowCardCore_component_characterLinkRowCardCore__name__0eZp0"
    value_class = "characterLinkRowCard_component_point__HsUZA"
    
    names = soup.find_all("div", class_=name_class)
    values = soup.find_all("span", class_=value_class)
    
    if len(names) != len(values):
        print(f"Warning: Number of names ({len(names)}) and values ({len(values)}) do not match in {filepath}")
    
    for name_div, value_span in zip(names, values):
        name = name_div.get_text(strip=True)
        value_text = value_span.get_text(strip=True)
        try:
            value = float(value_text)
        except ValueError:
            print(f"Skipping {name} with invalid value: {value_text}")
            continue
            
        data.append({"Name": name, metric_name: value})
        
    df = pd.DataFrame(data)
    print(f"Extracted {len(df)} records for {metric_name}")
    return df

# 1. Extract data from HTML files
dfs = []
for metric, filename in files.items():
    filepath = os.path.join(base_dir, "data", filename)
    if os.path.exists(filepath):
        df = extract_data_from_html(filepath, metric)
        dfs.append(df)
    else:
        print(f"Error: File not found: {filepath}")

# 2. Merge HTML data
if not dfs:
    print("No data extracted from HTML files.")
    exit()

merged_df = dfs[0]
for df in dfs[1:]:
    merged_df = pd.merge(merged_df, df, on="Name", how="outer")

print("\nMerged HTML Data (First 5 rows):")
print(merged_df.head())

# 3. Load Weight Data from CSV
if os.path.exists(csv_path):
    print(f"\nLoading weight data from {csv_path}...")
    weight_df = pd.read_csv(csv_path)
    # Keep only relevant columns if needed, or just merge all
    # Columns: Name,Bust,Min-Weight,Max-Weight,Mean-Weight,Netkeiba ID
    # Note: CSV has 'Bust' column which might duplicate the HTML 'Bust'. 
    # Let's rename CSV 'Bust' to 'Bust_CSV' to avoid collision or just drop it if we trust HTML more.
    # The prompt implies merging extracted data WITH weight data.
    # Let's keep specific columns from CSV: Name, Mean-Weight (or all weights)
    
    cols_to_use = ["Name", "Mean-Weight", "Min-Weight", "Max-Weight"]
    weight_df_subset = weight_df[cols_to_use]
    
    # Merge with the main dataframe
    final_df = pd.merge(merged_df, weight_df_subset, on="Name", how="inner") # Inner join to keep only those with weight data? Or outer?
    # User said "Merge this data with existing bust and weight data". 
    # Since covariance requires all metrics to be present, inner join makes sense for the covariance matrix calculation.
    # But for the dataset itself, outer might be better. 
    # For covariance matrix, pandas will drop NaNs pairwise or listwise.
    
    print(f"\nFinal merged dataset size: {len(final_df)}")
else:
    print(f"Error: CSV file not found: {csv_path}")
    final_df = merged_df

# 4. Calculate Covariance Matrix
# features = ["Bust", "Waist", "Hip", "Height", "Mean-Weight"]
# We need to ensure these columns exist
available_columns = [col for col in ["Bust", "Waist", "Hip", "Height", "Mean-Weight"] if col in final_df.columns]

if len(available_columns) > 1:
    print(f"\nCalculating Covariance Matrix for: {available_columns}")
    # Drop rows with missing values in these columns for accurate covariance
    cov_df = final_df[available_columns].dropna()
    print(f"Data points used for covariance: {len(cov_df)}")
    
    cov_matrix = cov_df.cov()
    print("\nCovariance Matrix:")
    print(cov_matrix)
    
    # Also print Correlation Matrix for easier interpretation
    print("\nCorrelation Matrix:")
    print(cov_df.corr())
    
    # Save the result
    output_path = os.path.join(base_dir, "data", "uma_body_metrics_covariance.csv")
    cov_matrix.to_csv(output_path)
    print(f"\nCovariance matrix saved to {output_path}")

    # Save the full merged data
    full_data_path = os.path.join(base_dir, "data", "uma_full_body_metrics.csv")
    final_df.to_csv(full_data_path, index=False)
    print(f"Full combined data saved to {full_data_path}")

else:
    print("Not enough columns for covariance calculation.")
