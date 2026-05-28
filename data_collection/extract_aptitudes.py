
import pandas as pd
import re
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
dist_file = os.path.join(base_dir, "data", "距離適正.txt")
surface_file = os.path.join(base_dir, "data", "芝ダート適正.txt")
main_csv = os.path.join(base_dir, "data", "uma_full_body_metrics.csv")
output_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")


def clean_name(raw_name):
    # Format: "NameのアイコンName" -> "Name"
    if "のアイコン" in raw_name:
        parts = raw_name.split("のアイコン")
        return parts[0].strip()
    return raw_name.strip()

def get_base_name(name):
    # Remove (...) from name to find the base character name
    # e.g., "トウカイテイオー(新衣装)" -> "トウカイテイオー"
    return re.sub(r"\(.+?\)", "", name).strip()

def parse_aptitude_file(filepath, aptitude_type):
    data = []
    
    # Define headers based on file type
    if aptitude_type == "distance":
        headers = ["Short", "Mile", "Middle", "Long"]
    else: # surface
        headers = ["Turf", "Dirt"]

    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return pd.DataFrame(columns=["Name"] + headers)

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        parts = line.split()
        if not parts:
            continue
        
        # Determine if line looks like data
        # Distance: Name + 4 chars
        # Surface: Name + 2 chars
        
        valid_ranks = set("SABCDEFG")
        
        if aptitude_type == "distance":
            if len(parts) >= 2:
                # Check from the end for ranks
                # We need 4 ranks.
                if len(parts) >= 5:
                    potential_ranks = parts[-4:]
                    if all(len(p)==1 and p in valid_ranks for p in potential_ranks):
                        name_part = "".join(parts[:-4])
                        cleaned_name = clean_name(name_part)
                        row = {"Name": cleaned_name}
                        row.update(zip(headers, potential_ranks))
                        data.append(row)
                        
        elif aptitude_type == "surface":
             if len(parts) >= 3:
                potential_ranks = parts[-2:]
                if all(len(p)==1 and p in valid_ranks for p in potential_ranks):
                    name_part = "".join(parts[:-2])
                    cleaned_name = clean_name(name_part)
                    row = {"Name": cleaned_name}
                    row.update(zip(headers, potential_ranks))
                    data.append(row)

    df = pd.DataFrame(data)
    print(f"Extracted {len(df)} records from {os.path.basename(filepath)}")
    return df

# 1. Parse files
print("Parsing Distance Aptitudes...")
dist_df = parse_aptitude_file(dist_file, "distance")

print("\nParsing Surface Aptitudes...")
surface_df = parse_aptitude_file(surface_file, "surface")

# 2. Merge Aptitudes first (Full Outer Join on Name because some might be missing in one?)
# Actually, GameWith usually lists all. Let's merge on keys.
if not dist_df.empty and not surface_df.empty:
    aptitude_df = pd.merge(dist_df, surface_df, on="Name", how="outer")
elif not dist_df.empty:
    aptitude_df = dist_df
else:
    aptitude_df = surface_df

print(f"\nTotal Aptitude Records: {len(aptitude_df)}")

# 3. Merge with Body Metrics
if os.path.exists(main_csv):
    print(f"\nLoading main data from {main_csv}...")
    main_df = pd.read_csv(main_csv)
    

    # Create BaseName column in Aptitude DF for matching
    aptitude_df["BaseName"] = aptitude_df["Name"].apply(get_base_name)
    
    # Merge on BaseName -> Name in main_df
    # We want to keep all Aptitude rows (variations) and attach Body Metrics to them.
    merged_df = pd.merge(aptitude_df, main_df, left_on="BaseName", right_on="Name", how="left", suffixes=("", "_Main"))
    
    # Filter out seasonal characters (names with parentheses)
    # Check for both half-width and full-width just in case
    merged_df = merged_df[~merged_df["Name"].str.contains(r"\(|（", regex=True)]

    # Clean up columns (Name_Main is redundant if we assume match)
    if "Name_Main" in merged_df.columns:
        del merged_df["Name_Main"]
    
    # Save
    merged_df.to_csv(output_csv, index=False)
    print(f"\nSaved merged data to {output_csv}")
    print(f"Total Rows: {len(merged_df)}")
    print(merged_df.head())
    
else:
    print(f"Main CSV not found: {main_csv}")
