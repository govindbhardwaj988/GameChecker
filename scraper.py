import requests
from bs4 import BeautifulSoup

def scrape_steam_game(url):
    try:
        # 1. Fetch the page
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers)
        
        if response.status_code != 200:
            return None, "Failed to load page"

        soup = BeautifulSoup(response.text, 'html.parser')

        # 2. Get Title
        title = soup.find('div', class_='apphub_AppName')
        if title:
            title = title.text.strip()
        else:
            title = "Unknown Game"

        # 3. Get Requirements Section
        # Steam stores requirements in a specific div class
        reqs_div = soup.find('div', class_='sysreq_contents')
        
        if not reqs_div:
            return title, "No system requirements found on this page."

        # Extract raw text from the Minimum section
        raw_text = reqs_div.get_text(separator="\n", strip=True)
        
        return title, raw_text

    except Exception as e:
        return None, str(e)

# Test it immediately if run directly
if __name__ == "__main__":
    test_url = input("Paste a Steam URL to test: ")
    name, data = scrape_steam_game(test_url)
    print(f"\nFound: {name}")
    print(f"Data Sample: {data[:200]}...")