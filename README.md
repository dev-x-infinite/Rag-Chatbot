# Medical Chatbot (RAG) — Streamlit Version

A simple RAG-based medical chatbot: Streamlit UI + LangChain + Pinecone vector store.

## How it works
1. Open the Streamlit app and upload a medical PDF from the sidebar.
2. The app checks `ingested_files.json` (a small local manifest) to see if a file with that **exact filename** was already ingested before.
   - **Already indexed** → ingestion is skipped, you can start chatting immediately.
   - **New file** → it's split into chunks, embedded (free local model), and uploaded to Pinecone. The filename is then added to the manifest so it won't be re-ingested next time.
3. Ask a question → it's embedded → matched against Pinecone → top chunks + question sent to the LLM → answer shown, with sources.

`ingest.py` still exists as an optional standalone script if you'd rather bulk-load a folder of PDFs before running the app, but the app itself now handles ingestion automatically through the upload widget.

## Setup

### 1. Clone/copy the folder and install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get free API keys
- **Pinecone**: https://www.pinecone.io/ → create account → copy API key.
- **Groq**: https://console.groq.com/ → create account → copy API key (free, fast LLM, no OpenAI billing needed).

### 3. Set up environment variables
Copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

### 4. Run the chatbot
```bash
streamlit run app.py
```
Open the local URL Streamlit gives you (usually http://localhost:8501). Upload a medical PDF from the sidebar — first time it'll ingest, every time after (same filename) it'll skip straight to chat.

## Project Structure
```
medical-chatbot/
├── data/                  # optional: PDFs for bulk ingest via ingest.py
├── ingest.py              # optional standalone bulk-ingest script
├── app.py                 # Streamlit app: upload + smart ingest + chat
├── ingested_files.json    # auto-created — tracks which filenames are indexed
├── requirements.txt
├── .env.example
└── README.md
```

## Notes / Talking points for interviews
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` — free, local, 384-dim, no API cost. Swap for OpenAI embeddings if you want higher quality (just change dimension in Pinecone accordingly).
- **LLM**: Groq's `llama-3.1-8b-instant` — very fast inference, free tier. Swap for OpenAI/Anthropic model if needed.
- **RAG pattern**: retriever (Pinecone, top-k=3) → stuff chain → prompt grounds the LLM strictly in retrieved context to reduce hallucination on medical facts.
- **Why Pinecone**: managed vector DB, handles scale/indexing so you don't build your own ANN search.
- **Duplicate-ingestion guard**: a local JSON manifest (`ingested_files.json`) maps filename → chunk count. On upload, the app checks this manifest first — same filename skips straight to the query stage; a new filename gets chunked, embedded, and added to Pinecone, then recorded in the manifest. This avoids wasting embedding calls and creating duplicate vectors for the same document.
- **Extendable**: swap filename-based dedup for content-hash-based dedup (in case a file is renamed), add conversational memory, add re-ranking, or support deleting a file's vectors from Pinecone when removed from the manifest.