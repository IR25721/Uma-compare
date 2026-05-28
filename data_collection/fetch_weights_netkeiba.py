import csv
import requests
from bs4 import BeautifulSoup
import time
import re
import os
import urllib.parse
import statistics

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
input_csv_path = os.path.join(base_dir, "data", "bust_size.csv")
output_csv_path = os.path.join(base_dir, "data", "bust_size_with_weight.csv")

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'ja,en-US;q=0.7,en;q=0.3',
    'Referer': 'https://db.netkeiba.com/'
}

def get_netkeiba_id(name):
    queries = [name]
    if " " in name:
        queries.append(name.replace(" ", ""))
    if "・" in name:
        queries.append(name.replace("・", ""))

    for q in queries:
        try:
            encoded_name = q.encode('euc-jp')
            query = urllib.parse.quote(encoded_name)
            search_url = f"https://db.netkeiba.com/?pid=horse_list&word={query}"
            
            response = requests.get(search_url, headers=HEADERS, timeout=10)
            response.encoding = 'euc-jp'
            
            if "/horse/" in response.url and "horse_list" not in response.url:
                match = re.search(r"/horse/(\d+)/", response.url)
                if match:
                    return match.group(1)

            soup = BeautifulSoup(response.text, "html.parser")
            target_table = soup.find("table", summary="検索結果")
            
            if not target_table:
                tables = soup.find_all("table", class_="nk_tb_common")
                for table in tables:
                     if table.find("tr"):
                         target_table = table
                         break
            
            if not target_table:
                continue

            rows = target_table.find_all("tr")
            for row in rows:
                tds = row.find_all("td")
                if tds and len(tds) > 1:
                    # Look in any TD for a horse link
                    for td in tds:
                        a = td.find("a", href=re.compile(r"^/horse/\d+"))
                        if a:
                            match = re.search(r"/horse/(\d+)", a['href'])
                            if match:
                                return match.group(1)
        except Exception as e:
            print(f"Error searching {q}: {e}")
            
    return None

def get_horse_weight_stats(horse_id):
    # Use the result page directly: https://db.netkeiba.com/horse/result/ID/
    url = f"https://db.netkeiba.com/horse/result/{horse_id}/"
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.encoding = 'euc-jp' 
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Look for race results table
        # Structure is usually table.db_h_race_results
        table = soup.find("table", class_="db_h_race_results")
        if not table:
             return "Not Found"

        # Find "馬体重" column index
        headers = []
        header_row = table.find("tr")
        if header_row:
            headers = [th.get_text(strip=True) for th in header_row.find_all("th")]
        
        try:
            weight_index = headers.index("馬体重")
        except ValueError:
            return "Not Found"
            
        weights = []
        rows = table.find_all("tr")[1:] # Skip header
        for row in rows:
            tds = row.find_all("td")
            if len(tds) > weight_index:
                w_text = tds[weight_index].get_text(strip=True)
                # Format: 440(+2) or 440 or 計不
                if "計" in w_text or not w_text: continue
                match = re.search(r"(\d+)", w_text)
                if match:
                    weights.append(int(match.group(1)))
        
        if weights:
            min_w = min(weights)
            max_w = max(weights)
            avg_w = statistics.mean(weights)
            return f"{min_w}-{max_w} (Avg: {int(avg_w)})"
                
        return "Not Found"
        
    except Exception as e:
        print(f"Error fetching weight for ID {horse_id}: {e}")
        return "Error"

def main():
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
        
    updated_rows = []
    total = len(rows)
    
    print(f"Processing {total} horses...", flush=True)
    
    for i, row in enumerate(rows):
        name = row.get("Name")
        if not name:
            continue
            
        print(f"[{i+1}/{total}] {name}...", end=" ", flush=True)
        
        horse_id = get_netkeiba_id(name)
        
        if horse_id:
            weight_stats = get_horse_weight_stats(horse_id)
            print(f"ID: {horse_id}, Weight: {weight_stats}", flush=True)
            row["Horse Weight"] = weight_stats
            row["Netkeiba ID"] = horse_id
        else:
            print("ID Not Found", flush=True)
            row["Horse Weight"] = "Not Found"
            row["Netkeiba ID"] = ""
            
        updated_rows.append(row)
        time.sleep(1) 

    fieldnames = ["Name", "Bust", "Horse Weight", "Netkeiba ID"]
    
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
