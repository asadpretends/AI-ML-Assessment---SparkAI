import os
import requests
import zipfile
from tqdm import tqdm
from .config import Config

def download_and_extract():
    if not os.path.exists(Config.DATA_DIR):
        os.makedirs(Config.DATA_DIR)
    
    zip_path = os.path.join(Config.DATA_DIR, "data.zip")
    
    # Check if already extracted
    if os.path.exists(os.path.join(Config.DATA_DIR, 'hymenoptera_data')):
        print("Data already exists.")
        return

    print(f"Downloading {Config.DATA_URL}...")
    response = requests.get(Config.DATA_URL, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(zip_path, 'wb') as f, tqdm(total=total_size, unit='B', unit_scale=True) as bar:
        for data in response.iter_content(chunk_size=1024):
            f.write(data)
            bar.update(len(data))
            
    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(Config.DATA_DIR)
    
    os.remove(zip_path)
    print("Done.")

if __name__ == "__main__":
    download_and_extract()
