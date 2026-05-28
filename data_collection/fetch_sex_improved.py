import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import urllib.parse
import re

df = pd.read_csv('../data/uma_full_data_with_aptitude.csv')
names = df['Name'].unique()

headers = {
    'User-Agent': 'UmaCompareBot/1.0 (test@example.com) python-requests/2.x'
}

def get_sex_from_wikipedia(name):
    try:
        # Search for the horse on Wikipedia
        search_query = f"{name} 競走馬"
        search_url = f"https://ja.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(search_query)}&utf8=&format=json"
        
        res = requests.get(search_url, headers=headers)
        data = res.json()
        if 'query' in data and data['query']['search']:
            # Take the first search result's title
            title = data['query']['search'][0]['title']
            
            # Get the page text extract
            page_url = f"https://ja.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&titles={urllib.parse.quote(title)}&format=json"
            page_res = requests.get(page_url, headers=headers)
            page_data = page_res.json()
            pages = page_data['query']['pages']
            
            for page_id in pages:
                extract = pages[page_id].get('extract', '')
                
                # Check keywords in the extract
                if re.search(r'騸馬|セン馬|せん馬', extract):
                    return 'Gelding'
                elif '牝馬' in extract:
                    return 'Female'
                elif '牡馬' in extract:
                    return 'Male'
                    
                # If not found in extract, fetch full wikitext for infobox
                full_url = f"https://ja.wikipedia.org/w/api.php?action=query&prop=revisions&rvprop=content&titles={urllib.parse.quote(title)}&format=json&rvslots=main"
                full_res = requests.get(full_url, headers=headers)
                full_data = full_res.json()
                f_pages = full_data['query']['pages']
                for f_id in f_pages:
                    content = f_pages[f_id]['revisions'][0]['slots']['main']['*']
                    content_nospace = content.replace(" ", "").replace("　", "")
                    if "性別=牝" in content_nospace:
                        return 'Female'
                    elif "性別=牡" in content_nospace:
                        return 'Male'
                    elif "性別=騸" in content_nospace or "性別=せん" in content_nospace:
                        return 'Gelding'
    except Exception as e:
        print(f"Error fetching {name}: {e}")
        
    return 'Unknown'

results = []
for name in names:
    sex = get_sex_from_wikipedia(name)
    results.append({'Name': name, 'Sex': sex})
    print(f"{name}: {sex}")
    time.sleep(0.5)

res_df = pd.DataFrame(results)
res_df.to_csv('../data/uma_sex_data.csv', index=False)
print("Saved to ../data/uma_sex_data.csv")
print(res_df['Sex'].value_counts())
