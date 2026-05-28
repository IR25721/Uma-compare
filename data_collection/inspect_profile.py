import os
from bs4 import BeautifulSoup

def inspect_html():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    with open(os.path.join(base_dir, "data", "debug_profile.html"), "rb") as f:
        content = f.read()
        
    soup = BeautifulSoup(content, "html.parser", from_encoding="euc-jp")
    
    tables = soup.find_all("table")
    print(f"Found {len(tables)} tables.")
    
    for i, table in enumerate(tables):
        classes = table.get("class", [])
        summary = table.get("summary", "")
        print(f"Table {i}: class={classes}, summary={summary}")
        
        # Print first few headers
        headers = [th.get_text(strip=True) for th in table.find_all("th")[:5]]
        print(f"  Headers: {headers}")

if __name__ == "__main__":
    inspect_html()
