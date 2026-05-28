import requests
from bs4 import BeautifulSoup

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
}

def debug_direct_result(horse_id):
    url = f"https://db.netkeiba.com/horse/result/{horse_id}/"
    print(f"Fetching {url}")
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        print(f"Status: {response.status_code}")
        
        soup = BeautifulSoup(response.content, "html.parser", from_encoding="euc-jp")
        
        # Look for race results table
        # Table class db_h_race_results nk_tb_common
        
        tables = soup.find_all("table", class_="db_h_race_results")
        if tables:
            print(f"Found {len(tables)} result tables.")
            # Check headers
            headers = [th.get_text(strip=True) for th in tables[0].find_all("th")]
            print(f"Headers: {headers}")
        else:
            print("No db_h_race_results table found.")
            # Check for any table
            tables = soup.find_all("table")
            print(f"Total tables: {len(tables)}")
            
            # Print file size
            print(f"Content length: {len(response.content)}")
            
            # Save for inspection
            with open("debug_result_page.html", "wb") as f:
                f.write(response.content)

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    debug_direct_result("1989107699")
