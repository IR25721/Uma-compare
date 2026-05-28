import requests
from bs4 import BeautifulSoup
import urllib.parse
import sys

def debug_search(name):
    try:
        encoded_name = name.encode('euc-jp')
        query = urllib.parse.quote(encoded_name)
        search_url = f"https://db.netkeiba.com/?pid=horse_list&word={query}"
        
        print(f"Searching: {search_url}")
        response = requests.get(search_url, timeout=10)
        response.encoding = 'euc-jp'
        
        with open("debug_netkeiba.html", "w", encoding="utf-8") as f:
            f.write(response.text)
            
        print("Saved response to debug_netkeiba.html")
        
        if "該当するデータはありません" in response.text:
            print("No data found message present.")
        
        soup = BeautifulSoup(response.text, "html.parser")
        table = soup.find("table", class_="nk_tb_common")
        if table:
            print("Table nk_tb_common found.")
            rows = table.find_all("tr")
            print(f"Row count: {len(rows)}")
        else:
            print("Table nk_tb_common NOT found.")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    name = "メイショウドトウ"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    debug_search(name)
