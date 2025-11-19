# Context Search API

This project exposes a FastAPI service that lets you ingest local documents, embed them with a sentence-transformer model, and run semantic searches over the resulting vector index.

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000/ to use the bundled UI. From the page you can trigger a PDF folder scan, check indexed counts, and run searches. The `/health` endpoint reports model and index status.

## Ingesting content

The app ingests your cybersecurity PDFs for you:

- Place `.pdf` files inside the `pdfs/` directory.
- At startup the backend scans that directory, extracts text, chunks it, and adds the passages to the index.
- From the UI you can click **Scan PDFs** to pick up any new files without restarting.

If you still want to ingest custom text or files programmatically, the API is available:

- `POST /ingest` with a JSON body matching the `IngestRequest` schema.
- `POST /ingest/text` with raw text, optional metadata, and automatic chunking.
- `POST /ingest/file` by uploading a local file (HTML or plain text). Example with `curl`:

```bash
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@path/to/document.html" \
  -F 'metadata={"source":"document.html"}' \
  -F "split=true" \
  -F "chunk_size=400" \
  -F "chunk_overlap=50"
```

The backend extracts readable text from HTML, splits it into overlapping chunks, embeds each chunk, and stores chunk metadata (filename, chunk index, etc.).

## Searching

The UI calls `GET /search?q=...` directly. You can also use `POST /search` with a JSON body allowing stricter `k` control and optional metadata filters.

Example:

```bash
curl "http://localhost:8000/search?q=who%20is%20amr%20emara"
```

Results include the chunk text, cosine similarity score, and any metadata you supplied during ingestion. If you are not seeing matches, make sure you have ingested documents containing relevant text first.

Call `POST /ingest/pdfs` to trigger a rescan programmatically.
