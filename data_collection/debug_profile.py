import requests
from bs4 import BeautifulSoup
import re

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
}

def debug_profile(horse_id):
    url = f"https://db.netkeiba.com/horse/{horse_id}/"
    print(f"Fetching {url}")
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        # response.encoding = 'euc-jp' 
        # Let requests detect or use content? BeautifulSoup handles bytes better usually if charset is in meta
        
        print(f"Encoding detected: {response.encoding}")
        
        # Save raw html
        with open("debug_profile.html", "wb") as f:
            f.write(response.content)
            
        soup = BeautifulSoup(response.content, "html.parser", from_encoding="euc-jp")
        
        table = soup.find("table", class_="db_prof_table")
        if table:
            print("Found db_prof_table")
            # Print all th texts
            ths = table.find_all("th")
            for th in ths:
                print(f"TH: '{th.get_text(strip=True)}'")
                
            # Try to match
            target = table.find("th", string=re.compile("馬体重"))
            if target:
                print(f"Found match: {target}")
                td = target.find_next_sibling("td")
                print(f"TD: {td.get_text(strip=True) if td else 'None'}")
            else:
                print("No '馬体重' th found.")
        else:
            print("db_prof_table NOT found")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Rice Shower ID: 1989107699
    debug_profile("1989107699")
