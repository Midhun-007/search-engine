import os
import json
import urllib.request

METADATA_URL = "https://huggingface.co/datasets/merve/coco/resolve/main/annotations/captions_train2017.json"
JSON_PATH = "captions_train2017.json"
OUTPUT_PATH = "coco_10k_metadata.json"

def download_and_extract_10k():
    print("Starting COCO 10k Metadata downloader...")
    
    if not os.path.exists(JSON_PATH):
        print(f"Downloading COCO train annotations from {METADATA_URL}...")
        print("This file is around 19MB and should download quickly...")
        try:
            # Add User-Agent header to avoid HTTP 403 Forbidden from Hugging Face
            req = urllib.request.Request(
                METADATA_URL, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response, open(JSON_PATH, 'wb') as out_file:
                out_file.write(response.read())
            print("Download completed successfully!")
        except Exception as e:
            print(f"Error downloading annotations: {e}")
            return False
    else:
        print("COCO train annotations file already exists locally.")

    print("Parsing JSON metadata file...")
    try:
        with open(JSON_PATH, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading JSON: {e}")
        return False

    print("Extracting images and mapping captions...")
    
    # Map image_id -> list of captions
    image_to_captions = {}
    for ann in data.get('annotations', []):
        img_id = ann.get('image_id')
        caption = ann.get('caption', '').strip()
        if img_id not in image_to_captions:
            image_to_captions[img_id] = []
        image_to_captions[img_id].append(caption)

    # Compile the first 10,000 images
    images_list = data.get('images', [])
    print(f"Total images found in train set: {len(images_list)}")
    
    compiled_metadata = []
    count = 0
    
    for img in images_list:
        img_id = img.get('id')
        coco_url = img.get('coco_url')
        width = img.get('width')
        height = img.get('height')
        
        # If coco_url is missing, reconstruct it
        if not coco_url:
            coco_url = f"http://images.cocodataset.org/train2017/{img_id:012d}.jpg"
            
        # Get captions
        captions = image_to_captions.get(img_id, [])
        if not captions:
            continue
            
        # We concatenate all captions for rich semantic matching,
        # but keep a primary caption for display.
        primary_caption = captions[0]
        combined_caption = " | ".join(captions)
        
        compiled_metadata.append({
            "id": str(img_id),
            "url": coco_url,
            "caption": primary_caption,
            "search_text": combined_caption,
            "width": width,
            "height": height
        })
        
        count += 1
        if count >= 10000:
            break

    print(f"Extracted metadata for {len(compiled_metadata)} images.")
    
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(compiled_metadata, f, indent=2)
        
    print(f"Saved compiled 10k index to {OUTPUT_PATH}")
    
    # Optional clean up of the raw file to save space
    try:
        os.remove(JSON_PATH)
        print("Cleaned up raw annotations file.")
    except Exception:
        pass
        
    return True

if __name__ == "__main__":
    download_and_extract_10k()
