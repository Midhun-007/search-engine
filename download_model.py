import os
import urllib.request

MODEL_FILES = [
    "config.json",
    "pytorch_model.bin",
    "tokenizer_config.json",
    "vocab.txt",
    "tokenizer.json",
    "special_tokens_map.json"
]

REPO_URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
MODEL_DIR = "model"

def download_model():
    print(f"Creating local directory './{MODEL_DIR}'...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    for filename in MODEL_FILES:
        target_path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(target_path):
            file_size = os.path.getsize(target_path)
            # Skip if it looks downloaded (pytorch_model.bin is around 90MB)
            if filename != "pytorch_model.bin" or file_size > 80 * 1024 * 1024:
                print(f"File {filename} already exists and matches size. Skipping.")
                continue
                
        url = f"{REPO_URL}/{filename}"
        print(f"Downloading {filename} from Hugging Face...")
        
        try:
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            
            with urllib.request.urlopen(req) as response:
                total_size = int(response.getheader('Content-Length', 0))
                downloaded = 0
                block_size = 8192
                
                with open(target_path, 'wb') as out_file:
                    while True:
                        buffer = response.read(block_size)
                        if not buffer:
                            break
                        out_file.write(buffer)
                        downloaded += len(buffer)
                        
                        if total_size > 0:
                            percent = (downloaded / total_size) * 100
                            # Log progress every 2MB
                            if int(downloaded / block_size) % 250 == 0:
                                print(f"  Downloaded {downloaded / (1024*1024):.1f}MB / {total_size / (1024*1024):.1f}MB ({percent:.1f}%)")
                                
            print(f"Successfully downloaded {filename}!")
        except Exception as e:
            print(f"Error downloading {filename}: {e}")
            return False
            
    print("All model files downloaded successfully!")
    return True

if __name__ == "__main__":
    download_model()
