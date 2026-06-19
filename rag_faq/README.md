# Production-Ready RAG FAQ System

A modular, production-ready Retrieval-Augmented Generation (RAG) system built from scratch in Python. The system fetches FAQ documents from either a local JSON file or MongoDB, chunks them, generates dense vector representations using a SentenceTransformer model, stores them in ChromaDB, and builds a FAISS index for high-speed similarity retrieval. A FastAPI server exposes endpoints to query the system, run ingestion dynamically, and check health.

---

## 1. Architecture Overview

```text
       INGESTION PIPELINE (Sync/CLI or API background thread)
       
  ┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
  │   JSON Source   │  or   │  MongoDB Source │ ──────> │ Mongo/JSON Extr │
  │ (faqs.json file)│       │ (BSON documents)│       │ (Fetch & Serialize)
  └─────────────────┘       └─────────────────┘       └────────┬────────┘
                                                               │
                                                               ▼
  ┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
  │   ChromaStore   │ <──── │  Embedder Model │ <──── │   FAQ Chunker   │
  │ (Batch Upsert)  │       │ (SentenceTransf)│       │ (Shape A & B)   │
  └─────────────────┘       └────────┬────────┘       └─────────────────┘
                                     │
                                     ▼
                            ┌─────────────────┐
                            │   FAISS Index   │ ────> Save to Disk (.index)
                            │  (Inner Product)│
                            └─────────────────┘
                            
       RETRIEVAL & QUERY PIPELINE (FastAPI Endpoint /ask)
       
  ┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
  │   User Query    │ ────> │  Embedder Model │ ────> │   FAISS Index   │
  │ ("How to reset")│       │ (Encode Single) │       │ (IP Search)     │
  └─────────────────┘       └─────────────────┘       └────────┬────────┘
                                                               │ Matches (IDs)
                                                               ▼
  ┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
  │   JSON Response │ <──── │ FAQResult list  │ <──── │   ChromaStore   │
  │ (Top-K Answers) │       │ (Ranked 1..K)   │       │ (Get by IDs)    │
  └─────────────────┘       └─────────────────┘       └─────────────────┘
```

---

## 2. Setup Instructions

### Prerequisites
- Python 3.8+ (tested and verified on **Python 3.13.2**)
- MongoDB (optional, if using database ingestion)

### Installation
1. Navigate to the project directory:
   ```bash
   cd RAG-PROJECT
   ```
2. Activate your virtual environment:
   - On Windows:
     ```powershell
     myvenv\Scripts\activate
     ```
   - On Linux/macOS:
     ```bash
     source myvenv/bin/activate
     ```
3. Install the dependencies:
   ```bash
   pip install -r rag_faq/requirements.txt
   ```

### Configuration
Configure your environmental variables in `rag_faq/.env`. The template comes with defaults:
```ini
# Data Source Selection ('json' or 'mongodb')
DATA_SOURCE_TYPE=json
JSON_DATA_PATH=./data/faqs.json

# MongoDB Settings
MONGO_URI=mongodb://localhost:27017
DB_NAME=faq_db
COLLECTION_NAME=faqs

# RAG/Model Settings
EMBED_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_db
FAISS_INDEX_PATH=./faiss_index/faq.index
FAISS_IDS_PATH=./faiss_index/faq_ids.npy
TOP_K=5

# API Server
API_HOST=0.0.0.0
API_PORT=8000
```

---

## 3. How to Run Ingestion

### Mode A: JSON Ingestion (Default)
Set `DATA_SOURCE_TYPE=json` in `.env`.
Run the pipeline directly from the `RAG-PROJECT` directory:
```bash
python -m rag_faq.scripts.ingest_pipeline
```

### Mode B: MongoDB Ingestion
1. Ensure your MongoDB server is running.
2. Set `DATA_SOURCE_TYPE=mongodb` and check `MONGO_URI` in `.env`.
3. Seed the database with 20 sample Shape A & B documents:
   ```bash
   python -m rag_faq.scripts.seed_mongo
   ```
4. Run the ingestion pipeline CLI to fetch from MongoDB, embed, and index:
   ```bash
   python -m rag_faq.scripts.ingest_pipeline
   ```

---

## 4. How to Start the API

Start the FastAPI application. From the `RAG-PROJECT` directory, run:
```bash
python -m rag_faq.main
```
Or start via `uvicorn` command line:
```bash
uvicorn rag_faq.main:app --reload --host 0.0.0.0 --port 8000
```
Open [http://localhost:8000/docs](http://localhost:8000/docs) in your browser to view the interactive Swagger documentation.

---

## 5. API Usage Examples

### A. Health Check (`GET /health`)
Verify system status and see document/index load status.
```bash
curl -X GET http://localhost:8000/health
```
**Example Response:**
```json
{
  "status": "ok",
  "chroma_count": 22,
  "faiss_loaded": true,
  "embed_model": "all-MiniLM-L6-v2"
}
```

### B. Trigger Ingestion (`POST /ingest`)
Triggers the ingestion pipeline inside FastAPI (runs asynchronously in a worker thread).
```bash
curl -X POST http://localhost:8000/ingest \
     -H "Content-Type: application/json" \
     -d '{"force_reload": true}'
```
**Example Response:**
```json
{
  "status": "success",
  "chunks_ingested": 22
}
```

### C. Ask FAQ Query (`POST /ask`)
Search the index for the top-k most similar questions.
```bash
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "How do I reset my account password?", "top_k": 2}'
```
**Example Response:**
```json
{
  "question": "How do I reset my account password?",
  "results": [
    {
      "rank": 1,
      "question": "How do I reset my password?",
      "answer": "Go to Settings > Security > Reset Password and follow the steps.",
      "score": 0.8876,
      "category": "account",
      "tags": ["password", "security", "reset"]
    },
    {
      "rank": 2,
      "question": "How do I enable two-factor authentication (2FA)?",
      "answer": "Go to Settings > Security > Two-Factor Authentication, scan the QR code using Google Authenticator, and enter the verification code.",
      "score": 0.5401,
      "category": "account",
      "tags": ["2fa", "security", "authenticator"]
    }
  ],
  "total_results": 2
}
```

---

## 6. How to Swap the Embedding Model

To change the sentence embedding model:
1. Open `.env` and change `EMBED_MODEL` to any Hugging Face sentence-transformer model (e.g., `multi-qa-MiniLM-L6-cos-v1`, `all-mpnet-base-v2`).
2. Run the ingestion pipeline again (`python -m rag_faq.scripts.ingest_pipeline` or `POST /ingest`) to regenerate embeddings and re-initialize the FAISS index with the new vector dimensions.

---

## 7. Scaling FAISS for Larger Datasets (> 500k documents)

For datasets under 500k, a flat index (`IndexFlatIP`) performs exact search and is extremely fast. However, query execution time scales linearly $O(N)$. For millions of records, swap to an inverted index (`IndexIVFFlat`) in `rag_faq/storage/faiss_index.py`:

```python
# 1. Define a flat inner product index as coarse partitioner
quantizer = faiss.IndexFlatIP(dim)

# 2. Instantiate inverted file index
# nlist is the number of clusters (typically sqrt(N) to 4*sqrt(N))
nlist = 2048 
index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

# 3. Train the partitioner on a subset of vector embeddings (mandatory before adding vectors)
index.train(embeddings_subset)

# 4. Add all vector embeddings to the index
index.add(embeddings)

# 5. Control recall accuracy vs query execution speed
index.nprobe = 64  # Higher matches exact flat search closer, but slower
```
This partition-based clustering reduces the vector search search space to a fraction of the full index, yielding sub-millisecond queries.
