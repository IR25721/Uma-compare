import csv
from bs4 import BeautifulSoup
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
html_file_path = os.path.join(base_dir, "data", "スリーサイズ（バスト） _ U-tools（ウマ娘攻略ツール集）.html")
output_csv_path = os.path.join(base_dir, "data", "bust_size.csv")

def extract_data():
    if not os.path.exists(html_file_path):
        print(f"Error: File not found at {html_file_path}")
        return

    with open(html_file_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    soup = BeautifulSoup(html_content, "html.parser")

    # Find all character items
    # Based on analysis: 
    # Item container: div with class starting with 'characterRankingItem_component_characterRankingItem'
    # Name: div with class starting with 'characterLinkRowCardCore_component_characterLinkRowCardCore__name'
    # Bust: span with class starting with 'characterLinkRowCard_component_point'

    # Since class names might have random suffixes (e.g., __0eZp0), we should partial match or just use the specific ones found if they are consistent. 
    # The file content showed specific ones, let's try to use those specific class names first, or a safer 'contains' approach.
    
    # Specific classes found in view_file output:
    name_class = "characterLinkRowCardCore_component_characterLinkRowCardCore__name__0eZp0"
    bust_class = "characterLinkRowCard_component_point__HsUZA"
    
    data = []
    
    # It seems the structure is a list of these items. Let's find all name elements directly as they seem unique enough, 
    # and for each name, we can find the associated bust size.
    # However, it's safer to iterate over the containers if possible to keep them linked.
    # The container class: characterRankingItem_component_characterRankingItem__iRT1K
    
    container_class = "characterRankingItem_component_characterRankingItem__iRT1K"
    
    items = soup.find_all("div", class_=container_class)
    
    print(f"Found {len(items)} items.")
    
    for item in items:
        name_tag = item.find("div", class_=name_class)
        bust_tag = item.find("span", class_=bust_class)
        
        if name_tag and bust_tag:
            name = name_tag.get_text(strip=True)
            bust = bust_tag.get_text(strip=True)
            data.append([name, bust])
        else:
            # Fallback if specific classes didn't work (maybe dynamic suffixes changed in other parts of file?)
            # But based on the snippet, they look generated but consistent within the file.
            pass

    # Write to CSV
    with open(output_csv_path, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Name", "Bust"])
        writer.writerows(data)

    print(f"Successfully extracted {len(data)} records to {output_csv_path}")

if __name__ == "__main__":
    extract_data()
