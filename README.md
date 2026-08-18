# Stelltech RAG Service

Backend API for the Stelltech AI chatbot — a Retrieval-Augmented Generation (RAG) system that answers questions about Stelltech using content scraped from stelltech.ai.

## How It Works

```
User Question
     │
     ▼
Embedding Model (BAAI/bge-small-en-v1.5)  ←── runs locally, no API
     │
     ▼
LanceDB Vector Store  ──── finds top 5 most relevant text chunks
     │
     ▼
nvidia/nemotron-3-nano-30b-a3b:free  ←── answers using ONLY the retrieved context
     │
     ▼
Streamed SSE Response  ──── sent to frontend in real-time
```

---

## Project Structure

```
rag-service/
├── app/
│   └── main.py              # FastAPI server — /health and /v1/chat endpoints
├── ingestion/
│   ├── ingest.py            # Builds the vector database from data/ files
│   └── test_query.py        # CLI tool to test retrieval without the server
├── data/                    # Markdown knowledge base (edit these to update chatbot)
│   ├── stelltech.ai.md
│   ├── stelltech.ai_about.md
│   ├── stelltech.ai_contact.md
│   ├── stelltech.ai_faq.md
│   ├── stelltech.ai_solutions_overview.md
│   ├── stelltech.ai_industries_overview.md
│   └── ... (50 total .md files)
├── lancedb_store/           # Auto-generated vector database (do not edit manually)
├── raw-data/                # Original scraped content before cleaning
├── cleaner.py               # Script to clean raw-data into the data/ format
├── .env                     # Your API keys (never commit this)
├── .env.example             # Template for .env
└── requirements.txt         # Python dependencies
```

---

## Setup

### 1. Create & activate a virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and fill in your values:



> The server uses the OpenAI-compatible client interface, so any compatible provider (Gemini, Claude, Ollama, Open -router etc.) works by changing these three values.

---

## Usage

### Step 1 — Build the vector database (required before first run)
```bash
python ingestion/ingest.py
```
This reads all `.md` files from `data/`, splits them into 300-token chunks, embeds them using `BAAI/bge-small-en-v1.5`, and stores them in `lancedb_store/`.

### Step 2 — Start the API server
```bash
uvicorn app.main:app --reload
```
Server runs at `http://127.0.0.1:8000`. The `--reload` flag automatically restarts when you edit `app/main.py`.

---

## API Endpoints

### `GET /health`
Verify the server is running.
```bash
curl http://127.0.0.1:8000/health
```
**Response:**
```json
{ "status": "ok" }
```

---

### `POST /v1/chat`
Send a question and receive a streamed Server-Sent Events (SSE) response.

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
     -H "Content-Type: application/json" \
     -d '{"question": "What industries does Stelltech serve?"}'
```

**SSE Event Types:**

| Event | Description |
|---|---|
| `event: sources` | JSON array of retrieved chunk sources + similarity scores (sent first) |
| `data: "..."` | Streamed text tokens from the LLM |
| `event: error` | Error message if something goes wrong |

---

## Updating the Knowledge Base

When you update content on stelltech.ai or edit any file in `data/`, you must regenerate the embeddings for the chatbot to learn the new information:

```bash
# 1. Stop the server (Ctrl+C)

# 2. Regenerate embeddings
python ingestion/ingest.py

# 3. Restart the server
uvicorn app.main:app --reload
```

> The ingest script uses `mode="overwrite"` — it always replaces the old database cleanly, so it is safe to re-run as many times as needed.

---

## Technical Configuration

| Setting | Value | File |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` (local) | `app/main.py`, `ingestion/ingest.py` |
| Vector store | LanceDB (`lancedb_store/`) | both |
| Chunk size | 300 tokens (~1200 chars) | `ingestion/ingest.py` |
| Chunk overlap | 30 tokens | `ingestion/ingest.py` |
| Chunks retrieved per query | Top 5 | `app/main.py` |
| LLM temperature | 0.0 (deterministic) | `app/main.py` |
| Max response tokens | 1024 | `app/main.py` |
