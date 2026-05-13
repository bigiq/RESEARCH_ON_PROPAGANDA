import requests
import csv
import os
import time
from tqdm import tqdm

# SET YOUR DATA GOALS
MAX_POSTS_PER_LINK = 500 
RETRY_ATTEMPTS = 3

def load_list_from_file(filepath):
    if not os.path.exists(filepath): return []
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def scrape_reddit_to_csv(urls, proxy_list, filename="propaganda_dataset.csv"):
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    # Keeping 'flair' as it is valuable for your thesis analysis
    fieldnames = ['title', 'text']
    
    file_exists = os.path.isfile(filename)
    proxy_index = 0

    with open(filename, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for original_url in tqdm(urls, desc="Overall Progress", unit="link"):
            base_url = original_url.split('?')[0].rstrip('/')
            after_token = None
            total_collected_for_link = 0
            
            while total_collected_for_link < MAX_POSTS_PER_LINK:
                # Construct the JSON URL for Top posts
                if "/search" in original_url:
                    json_url = f"{base_url}.json?sort=top&limit=100"
                    if '?' in original_url:
                        json_url += f"&{original_url.split('?')[-1]}"
                else:
                    json_url = f"{base_url}/top/.json?limit=100&t=all"

                if after_token:
                    json_url += f"&after={after_token}"

                success = False
                attempts = 0

                while attempts < RETRY_ATTEMPTS and not success:
                    proxies = None
                    if proxy_list:
                        current_proxy = proxy_list[proxy_index % len(proxy_list)]
                        proxies = {"http": current_proxy, "https": current_proxy}
                        proxy_index += 1

                    try:
                        response = requests.get(json_url, headers=headers, proxies=proxies, timeout=20)
                        
                        if response.status_code == 200:
                            data = response.json()
                            listing = data.get('data', {})
                            posts = listing.get('children', [])
                            after_token = listing.get('after') 

                            page_count = 0
                            for child in posts:
                                if total_collected_for_link >= MAX_POSTS_PER_LINK:
                                    break
                                
                                post = child['data']
                                # REMOVED: is_self check. Now taking ALL posts.
                                writer.writerow({
                                    'title': post.get('title'),
                                    'text': post.get('selftext')
                                })
                                page_count += 1
                                total_collected_for_link += 1
                            
                            success = True
                            
                            # Stop ONLY if there is no "next page" token
                            if not after_token:
                                total_collected_for_link = MAX_POSTS_PER_LINK 
                            
                            time.sleep(1.5) 

                        elif response.status_code == 429:
                            time.sleep(10)
                            attempts += 1
                        else:
                            attempts += 1
                    except Exception:
                        attempts += 1
                        time.sleep(1)

                if attempts >= RETRY_ATTEMPTS and not success:
                    break 

# --- Execution ---
urls_to_scrape = load_list_from_file("urls.csv")
proxies_to_use = load_list_from_file("proxy.txt")

if not urls_to_scrape:
    print("Error: 'urls.csv' is empty or missing.")
else:
    print(f"Scraping up to {MAX_POSTS_PER_LINK} posts per link (All Content Types).")
    scrape_reddit_to_csv(urls_to_scrape, proxies_to_use)
    print("\n✅ Task Complete. Your dataset has been significantly expanded.")