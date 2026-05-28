import requests
from bs4 import BeautifulSoup
import urllib.parse

def test_search(name):
    # Netkeiba uses EUC-JP for search queries usually, but let's try standard params first or manual encoding
    # Search URL: https://db.netkeiba.com/?pid=horse_list&word=NAME
    
    # Manually encoding to EUC-JP usually works best for these old sites
    encoded_name = name.encode('euc-jp')
    
    url = "https://db.netkeiba.com/?pid=horse_list"
    params = {"word": encoded_name}
    
    print(f"Searching for {name}...")
    try:
        response = requests.post(url, data={"word": encoded_name}) # Post often works better for search forms
        # Or GET with params
        # Let's try GET with properly encoded string in URL if POST fails or simple GET
        
        # Actually, netkeiba search form is usually GET ?pid=horse_list&word=...
        # But requests.get(url, params=...) might URL-encode as UTF-8 %...
        # Let's construct URL manually to be safe.
        
        query = urllib.parse.quote(encoded_name)
        full_url = f"https://db.netkeiba.com/?pid=horse_list&word={query}"
        
        print(f"URL: {full_url}")
        response = requests.get(full_url)
        response.encoding = 'euc-jp'
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Look for the first horse link in the table
        # Table class might be 'race_table_01' or similar
        # Links are like /horse/1996110113/
        
        # The list is usually in a table
        table = soup.find("table", class_="nk_tb_common") 
        if not table:
            # Maybe it redirected directly to the horse page? (happens if only 1 match sometimes?)
            if "/horse/" in response.url:
                print(f"Redirected to: {response.url}")
                return
            print("Table not found")
            return

        # Find first row's link
        # There might be header row
        rows = table.find_all("tr")
        for row in rows:
            td = row.find("td")
            if td:
                a = td.find("a")
                if a and "/horse/" in a.get("href"):
                    print(f"Found: {a.text.strip()} -> {a.get('href')}")
                    return
        
        print("No horse link found in table.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_search("メイショウドトウ")
