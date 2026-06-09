# COCO Semantic Search Engine

A local semantic search engine running vector retrieval on 10,000 images from the MS COCO dataset. It uses a SentenceTransformer model (`all-MiniLM-L6-v2`) to encode text queries and rank image captions using cosine similarity.

The frontend is served directly by the backend as a single, minimal search bar interface.

## Requirements

- Python 3.10+
- PyTorch
- Hugging Face transformers
- FastAPI
- uvicorn
- numpy

## File Structure

- `server.py`: FastAPI server that tokenizes queries, runs model inference, calculates cosine similarity, and serves the static frontend.
- `download_coco.py`: Compiles the metadata database containing S3 URLs and captions.
- `download_model.py`: Script that downloads the transformer configuration and weights directly from Hugging Face.
- `coco_10k_metadata.json`: Compiled metadata file containing 10,000 image entries.
- `embeddings.npy`: Precomputed and L2-normalized sentence vectors.
- `model/`: Folder containing local transformer model weights.
- `index.html` & `style.css`: Minimalist search interface.

## Running the Server

Activate the virtual environment and launch the backend:

```bash
source venv/bin/activate
python server.py
```

Once running, open your browser and navigate to:
`http://localhost:8000`

## API Endpoint

### Search
- **URL**: `/api/search`
- **Method**: `GET`
- **Query Parameter**: `q` (search query)
- **Response**: JSON object with query text, compute latency, and matched results.

```bash
curl "http://localhost:8000/api/search?q=motorcycle"
```
