import json
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.responses import ORJSONResponse, HTMLResponse
from typing import List, Dict, Any

from .chunking import chunk_text
from .vector_store import VectorStore
from .schemas import (
    IngestRequest,
    IngestTextRequest,
    SearchRequest,
    SearchResponse,
    SearchResponseHit,
)
from .settings import (
    TOP_K_DEFAULT,
    META_PATH,
    INDEX_PATH,
    EMBEDDING_MODEL_NAME,
    FRONTEND_PATH,
    PDF_DIR,
)
from .seed_data import SAMPLE_DOCUMENTS
from .text_extraction import extract_text

app = FastAPI(
    title="Context Search API",
    version="1.0.0",
    default_response_class=ORJSONResponse
)

# Load model + index once
STORE = VectorStore()


def _ingest_pdf_directory() -> Dict[str, Any]:
    processed_files = 0
    added_chunks = 0

    if not PDF_DIR.exists():
        return {"processed": processed_files, "added_chunks": added_chunks, "missing_dir": True}

    existing_sources = {
        meta.get("metadata", {}).get("source_path")
        for meta in STORE._meta
    }

    for path in sorted(PDF_DIR.glob("*.pdf")):
        source_path = str(path.resolve())
        if source_path in existing_sources:
            continue
        try:
            content = path.read_bytes()
        except OSError:
            continue

        try:
            text = extract_text(path.name, content).strip()
        except Exception:
            continue

        if not text:
            continue

        chunks = chunk_text(text, chunk_size=600, chunk_overlap=80)
        if not chunks:
            continue

        base_id = f"pdf-{path.stem}"
        total_chunks = len(chunks)
        metadata_base = {
            "source_filename": path.name,
            "source_path": source_path,
            "source_type": "pdf",
            "chunk_total": total_chunks,
        }

        items = []
        for idx, chunk in enumerate(chunks, start=1):
            metadata = dict(metadata_base)
            metadata["chunk_index"] = idx
            items.append({
                "id": f"{base_id}#chunk-{idx}" if total_chunks > 1 else base_id,
                "text": chunk,
                "metadata": metadata,
            })

        STORE.add(items)
        existing_sources.add(source_path)
        processed_files += 1
        added_chunks += len(items)

    return {"processed": processed_files, "added_chunks": added_chunks, "missing_dir": False}


bootstrap = _ingest_pdf_directory()

if not STORE._meta and not bootstrap["added_chunks"] and SAMPLE_DOCUMENTS:
    # Seed with demo content only if nothing else is available.
    STORE.add([doc.copy() for doc in SAMPLE_DOCUMENTS])

@app.get("/", response_class=HTMLResponse)
def home():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend file not found.")
    return FRONTEND_PATH.read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": EMBEDDING_MODEL_NAME,
        "docs": len(STORE._meta),
        "index_path": str(INDEX_PATH),
        "meta_path": str(META_PATH),
    }

@app.post("/ingest")
def ingest(req: IngestRequest):
    if not req.items:
        raise HTTPException(status_code=400, detail="No items provided.")
    added = STORE.add([i.model_dump() for i in req.items])
    return {"added": added, "total": len(STORE._meta)}

@app.post("/ingest/text")
def ingest_text(req: IngestTextRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text payload.")

    if req.split:
        chunks = chunk_text(
            text,
            chunk_size=req.split.chunk_size,
            chunk_overlap=req.split.chunk_overlap,
        )
    else:
        chunks = [text]

    if not chunks:
        raise HTTPException(status_code=400, detail="No usable text chunks produced.")

    base_id = req.id or f"doc-{uuid4().hex}"
    total = len(chunks)
    items = []

    for idx, chunk in enumerate(chunks, start=1):
        metadata = dict(req.metadata or {})
        metadata.setdefault("chunk_index", idx)
        metadata.setdefault("chunk_total", total)
        chunk_id = base_id if total == 1 else f"{base_id}#chunk-{idx}"
        items.append({"id": chunk_id, "text": chunk, "metadata": metadata})

    added = STORE.add(items)
    return {"added": added, "total": len(STORE._meta), "chunks": total}


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    metadata: str | None = Form(default=None),
    split: bool = Form(default=True),
    chunk_size: int = Form(default=400),
    chunk_overlap: int = Form(default=50),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        text = extract_text(file.filename or "document", content).strip()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}") from exc

    if not text:
        raise HTTPException(status_code=400, detail="No searchable text extracted from file.")

    try:
        metadata_obj: Dict[str, Any] = json.loads(metadata) if metadata else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="metadata must be valid JSON.") from exc

    metadata_obj = dict(metadata_obj or {})
    metadata_obj.setdefault("filename", file.filename)

    try:
        if split:
            chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        else:
            chunks = [text]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks available after processing file.")

    base_id = Path(file.filename or uuid4().hex).stem or f"doc-{uuid4().hex}"
    total = len(chunks)
    items = []
    for idx, chunk in enumerate(chunks, start=1):
        chunk_meta = dict(metadata_obj)
        chunk_meta.setdefault("chunk_index", idx)
        chunk_meta.setdefault("chunk_total", total)
        chunk_id = base_id if total == 1 else f"{base_id}#chunk-{idx}"
        items.append({"id": chunk_id, "text": chunk, "metadata": chunk_meta})

    added = STORE.add(items)
    return {"added": added, "total": len(STORE._meta), "chunks": total}

@app.get("/search", response_model=SearchResponse)
def search(q: str = Query(..., min_length=1), k: int = TOP_K_DEFAULT):
    matches = STORE.search(q, k)
    hits: List[SearchResponseHit] = []
    for idx, score in matches:
        m = STORE.get_meta(idx)
        hits.append(SearchResponseHit(
            id=m["id"],
            score=round(score, 6),
            text=m["text"],
            metadata=m.get("metadata", {})
        ))
    return SearchResponse(query=q, k=k, hits=hits)

@app.post("/search", response_model=SearchResponse)
def search_post(req: SearchRequest):
    matches = STORE.search(req.query, req.k, filters=req.filters)
    hits: List[SearchResponseHit] = []
    for idx, score in matches:
        m = STORE.get_meta(idx)
        hits.append(SearchResponseHit(
            id=m["id"],
            score=round(score, 6),
            text=m["text"],
            metadata=m.get("metadata", {})
        ))
    return SearchResponse(query=req.query, k=req.k, hits=hits)


@app.get("/documents")
def list_documents(limit: int = Query(20, ge=0, le=200), offset: int = Query(0, ge=0)):
    total = len(STORE._meta)
    end = min(total, offset + limit)
    docs: List[Dict[str, Any]] = []
    for idx in range(offset, end):
        meta = STORE.get_meta(idx)
        docs.append({
            "id": meta["id"],
            "metadata": meta.get("metadata", {}),
            "text_preview": meta["text"][:200],
        })
    return {"total": total, "limit": limit, "offset": offset, "items": docs}


@app.post("/ingest/pdfs")
def ingest_pdfs():
    result = _ingest_pdf_directory()
    result["total_documents"] = len(STORE._meta)
    return result
