import requests
from bs4 import BeautifulSoup
import re
import statistics

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
}

def debug_race_results(horse_id):
    url = f"https://db.netkeiba.com/horse/{horse_id}/"
    print(f"Fetching {url}")
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        soup = BeautifulSoup(response.content, "html.parser", from_encoding="euc-jp")
        
        # Find race results table
        # Class usually db_h_race_results nk_tb_common
        table = soup.find("table", class_="db_h_race_results")
        if not table:
             print("db_h_race_results not found")
             return

        # Find "馬体重" column index
        headers = [th.get_text(strip=True) for th in table.find_all("th")]
        print(f"Headers: {headers}")
        
        try:
            weight_index = headers.index("馬体重")
        except ValueError:
            print("'馬体重' not found in headers")
            return
            
        print(f"Weight column index: {weight_index}")
        
        weights = []
        rows = table.find_all("tr")[1:] # Skip header
        for row in rows:
            tds = row.find_all("td")
            if len(tds) > weight_index:
                w_text = tds[weight_index].get_text(strip=True)
                # Format: 440(+2) or 440
                # Extract number
                match = re.search(r"(\d+)", w_text)
                if match:
                    weights.append(int(match.group(1)))
        
        if weights:
            print(f"Found {len(weights)} weights: {weights}")
            print(f"Min: {min(weights)}, Max: {max(weights)}, Avg: {statistics.mean(weights):.1f}")
        else:
            print("No weights extracted.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    debug_race_results("1989107699")
