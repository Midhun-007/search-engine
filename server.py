import os
import json
import math
import time
import numpy as np
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import torch
from transformers import AutoTokenizer, AutoModel
from download_coco import download_and_extract_10k
from download_model import download_model

# Initialize FastAPI App
app = FastAPI(title="COCO Semantic Search Engine Backend")

# Enable CORS
app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

# Global variables
DEVICE = "cpu"
MODEL_DIR = "./model"
METADATA_PATH = "coco_10k_metadata.json"
EMBEDDINGS_CACHE = "embeddings.npy"

model = None
tokenizer = None
metadata = []
image_embeddings = None

# Mean Pooling - Take attention mask into account for correct averaging of word vectors
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] # First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def load_ml_resources():
    global model, tokenizer, metadata, image_embeddings
    
    # 1. Bootstrap COCO metadata if not exists
    if not os.path.exists(METADATA_PATH):
        print("Metadata file not found. Bootstrapping COCO 10k database...")
        success = download_and_extract_10k()
        if not success:
            raise RuntimeError("Failed to bootstrap COCO 10k metadata.")
            
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    print(f"Loaded {len(metadata)} COCO image metadata records.")

    # 2. Download model files if not exists
    if not os.path.exists(MODEL_DIR) or not os.path.exists(os.path.join(MODEL_DIR, "pytorch_model.bin")):
        print("Model files not found locally. Triggering direct download...")
        success = download_model()
        if not success:
            raise RuntimeError("Failed to download model files.")

    # 3. Load Model and Tokenizer from local folder
    print(f"Loading transformer model from '{MODEL_DIR}' on {DEVICE}...")
    start_time = time.time()
    model = AutoModel.from_pretrained(MODEL_DIR).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    print(f"Loaded transformer model in {time.time() - start_time:.2f} seconds.")

    # 4. Check and load or compute embeddings
    if os.path.exists(EMBEDDINGS_CACHE):
        print(f"Loading cached embeddings from {EMBEDDINGS_CACHE}...")
        image_embeddings = np.load(EMBEDDINGS_CACHE)
        print(f"Loaded embeddings matrix shape: {image_embeddings.shape}")
    else:
        print("Cached embeddings not found. Generating semantic embeddings for 10k COCO captions...")
        print("This runs once on initial boot and compiles the sentence vectors.")
        
        texts = [item["search_text"] for item in metadata]
        batch_size = 128
        all_embeddings = []
        
        start_time = time.time()
        
        # Batch inference to avoid memory limits and speed up execution
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize & encode captions
            inputs = tokenizer(
                batch_texts, 
                padding=True, 
                truncation=True, 
                max_length=128,
                return_tensors="pt"
            ).to(DEVICE)
            
            with torch.no_grad():
                model_output = model(**inputs)
                
            # Perform mean pooling
            batch_vecs = mean_pooling(model_output, inputs['attention_mask'])
            
            # L2 Normalize the vectors for cosine similarity calculation
            batch_vecs = batch_vecs / batch_vecs.norm(dim=-1, keepdim=True)
            all_embeddings.append(batch_vecs.numpy())
            
            completed = min(i + batch_size, len(texts))
            if completed % 1024 == 0 or completed == len(texts):
                print(f"Embedded {completed}/{len(texts)} captions...")

        image_embeddings = np.vstack(all_embeddings)
        np.save(EMBEDDINGS_CACHE, image_embeddings)
        print(f"Generated and cached embeddings in {time.time() - start_time:.2f} seconds!")

@app.on_event("startup")
def startup_event():
    load_ml_resources()

@app.get("/api/search")
def search(q: str = Query("", description="The semantic search query")):
    if not q or not q.strip():
        return []
    
    start_time = time.time()
    
    # 1. Compute embedding for user's query
    inputs = tokenizer(
        [q], 
        padding=True, 
        truncation=True, 
        max_length=128,
        return_tensors="pt"
    ).to(DEVICE)
    
    with torch.no_grad():
        model_output = model(**inputs)
        
    query_vec = mean_pooling(model_output, inputs['attention_mask'])
    
    # Normalize query vector
    query_vec = query_vec / query_vec.norm(dim=-1, keepdim=True)
    query_vector = query_vec[0].numpy()
    
    # 2. Compute Cosine Similarity (Dot product of normalized vectors)
    similarities = np.dot(image_embeddings, query_vector)
    
    # 3. Sort indices in descending order and slice top 20
    top_indices = np.argsort(similarities)[::-1][:20]
    
    # 4. Formulate response payload
    results = []
    for idx in top_indices:
        score = float(similarities[idx])
        # Map values above a threshold or just return them
        item = metadata[idx]
        results.append({
            "id": item["id"],
            "url": item["url"],
            "caption": item["caption"],
            "score": score
        })
        
    latency_ms = (time.time() - start_time) * 1000
    print(f"Query: '{q}' | Results: {len(results)} | Latency: {latency_ms:.2f}ms")
    
    return {
        "query": q,
        "latency_ms": latency_ms,
        "results": results
    }

# Serve static frontend files
@app.get("/")
def read_root():
    return FileResponse("index.html")

@app.get("/style.css")
def read_style():
    return FileResponse("style.css")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
