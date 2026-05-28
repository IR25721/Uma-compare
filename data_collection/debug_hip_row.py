
import re
from bs4 import BeautifulSoup

import os
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
filePath = os.path.join(base_dir, "data", "スリーサイズ（ヒップ） _ U-tools（ウマ娘攻略ツール集）.html")
target_name = "アイネスフウジン"

with open(filePath, "r", encoding="utf-8") as f:
    content = f.read()

soup = BeautifulSoup(content, "html.parser")

# Find the name div
name_div = soup.find(string=target_name)
if name_div:
    parent_row = name_div.find_parent("a") # Assuming it's inside an <a> tag as seen before
    if parent_row:
        print(f"Row found for {target_name}")
        print("Text in row:", parent_row.get_text(separator="|", strip=True))
        print("HTML of row:", parent_row.prettify())
    else:
        # Fallback to finding the container div if not a
        print("Parent <a> not found, checking parents...")
        curr = name_div.parent
        for _ in range(5):
             print(f"Parent tag: {curr.name}, Class: {curr.get('class')}")
             if curr.name == 'div' and 'characterLinkRowCardCore' in str(curr.get('class')):
                 print("Likely row container found.")
                 print("Text:", curr.get_text(separator="|", strip=True))
                 break
             curr = curr.parent
else:
    print(f"Character {target_name} not found.")
