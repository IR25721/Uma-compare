import csv
import requests
from bs4 import BeautifulSoup
import time
import re
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv_path = os.path.join(base_dir, "data", "bust_size.csv")
output_csv_path = os.path.join(base_dir, "data", "bust_size_with_weight.csv")

def get_wiki_url(name):
    return f"https://ja.wikipedia.org/wiki/{name}"

def get_wiki_url_disambiguation(name):
    return f"https://ja.wikipedia.org/wiki/{name}_(競走馬)"

def fetch_weight(name):
    # Try basic URL first, then _(競走馬)
    urls_to_try = [get_wiki_url(name), get_wiki_url_disambiguation(name)]
    
    for url in urls_to_try:
        try:
            print(f"Fetching {url}...", flush=True)
            response = requests.get(url, timeout=10)
            
            if response.status_code == 404:
                print(f"  -> 404 Not Found", flush=True)
                continue
            elif response.status_code != 200:
                print(f"  -> Failed: {response.status_code}", flush=True)
                continue
                
            soup = BeautifulSoup(response.content, "html.parser")
            
            # Look for "馬体重" in th
            target_th = soup.find("th", string=re.compile("馬体重"))
            
            if target_th:
                td = target_th.find_next_sibling("td")
                if td:
                    weight_text = td.get_text(strip=True)
                    # Clean text: remove citations [1] and newlines
                    weight_text = re.sub(r"\[\d+\]", "", weight_text)
                    weight_text = weight_text.replace("\n", " ").strip()
                    return weight_text
            else:
                print(f"  -> '馬体重' not found in page.", flush=True)
            
        except requests.exceptions.Timeout:
            print(f"  -> Timeout fetching {url}", flush=True)
        except Exception as e:
            print(f"  -> Error processing {name}: {e}", flush=True)
            
    return "Not Found"

def main():
    # Read input CSV
    if not os.path.exists(input_csv_path):
        print(f"Input file not found: {input_csv_path}")
        return

    try:
        with open(input_csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return
        
    if not rows:
        print("CSV is empty.")
        return

    print(f"Processing {len(rows)} horses...", flush=True)
    
    # Process each horse
    updated_rows = []
    for i, row in enumerate(rows):
        name = row.get("Name")
        if not name:
            print(f"Skipping row {i+1} due to missing Name.", flush=True)
            continue
            
        print(f"[{i+1}/{len(rows)}] Processing {name}...", flush=True)
        
        weight = fetch_weight(name)
        print(f"  -> Weight: {weight}", flush=True)
        
        row["Horse Weight"] = weight
        updated_rows.append(row)
        
        time.sleep(1)

    # Write output CSV
    fieldnames = ["Name", "Bust", "Horse Weight"]
    
    try:
        with open(output_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(updated_rows)
        print(f"Done! Saved to {output_csv_path}", flush=True)
    except Exception as e:
        print(f"Error writing CSV: {e}", flush=True)

if __name__ == "__main__":
    main()
