import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import json
import urllib.parse

df = pd.read_csv('../data/uma_full_data_with_aptitude.csv')
names = df['Name'].unique()

def get_sex_from_wikipedia(name):
    # Try searching wikipedia
    search_url = f"https://ja.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(name + ' 競走馬')}&utf8=&format=json"
    try:
        res = requests.get(search_url)
        data = res.json()
        if data['query']['search']:
            title = data['query']['search'][0]['title']
            
            page_url = f"https://ja.wikipedia.org/w/api.php?action=query&prop=revisions&rvprop=content&titles={urllib.parse.quote(title)}&format=json&rvslots=main"
            page_res = requests.get(page_url)
            page_data = page_res.json()
            pages = page_data['query']['pages']
            for page_id in pages:
                content = pages[page_id]['revisions'][0]['slots']['main']['*']
                if "性別 = 牝" in content.replace(" ", "") or "牝馬" in content[:1000]:
                    return "Female"
                elif "性別 = 牡" in content.replace(" ", "") or "牡馬" in content[:1000]:
                    return "Male"
                elif "性別 = 騸" in content.replace(" ", "") or "騸馬" in content[:1000] or "せん馬" in content[:1000]:
                    return "Gelding"
    except Exception as e:
        print(f"Error for {name}: {e}")
    return "Unknown"

results = []
for name in names:
    sex = get_sex_from_wikipedia(name)
    results.append({'Name': name, 'Sex': sex})
    time.sleep(0.1)

res_df = pd.DataFrame(results)
res_df.to_csv('uma_sex_data.csv', index=False)
print("Finished. Saved to uma_sex_data.csv")
print(res_df['Sex'].value_counts())
