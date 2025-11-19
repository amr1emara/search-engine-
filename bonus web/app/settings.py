from pathlib import Path

# Model name: small, fast, good quality
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Storage locations
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

INDEX_PATH = DATA_DIR / "index.faiss"
META_PATH = DATA_DIR / "store.jsonl"

# Search defaults
TOP_K_DEFAULT = 5

# Frontend
FRONTEND_PATH = Path(__file__).resolve().parent.parent / "amr week1.html"

# PDF ingestion
PDF_DIR = Path(__file__).resolve().parent.parent / "pdfs"
