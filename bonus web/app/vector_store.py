import json
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Set

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .settings import EMBEDDING_MODEL_NAME, INDEX_PATH, META_PATH

def _normalize(vecs: np.ndarray) -> np.ndarray:
    # cosine sim via inner product: normalize vectors
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / norms


def _metadata_matches(entry: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    if not filters:
        return True
    metadata = entry.get("metadata", {}) or {}
    for key, expected in filters.items():
        if entry.get(key) == expected:
            continue
        if metadata.get(key) == expected:
            continue
        return False
    return True

class VectorStore:
    """
    FAISS IndexFlatIP + JSONL metadata store.
    """
    def __init__(self, index_path: Path = INDEX_PATH, meta_path: Path = META_PATH):
        self.index_path = index_path
        self.meta_path = meta_path
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.dim = self.model.get_sentence_embedding_dimension()

        self._meta: List[Dict[str, Any]] = []  # [{id, text, metadata}]
        self._index = None

        self._load()

    def _create_index(self):
        # Inner product index; we normalize vectors, so it equals cosine similarity
        return faiss.IndexFlatIP(self.dim)

    def _load(self):
        # metadata
        if self.meta_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as f:
                self._meta = [json.loads(line) for line in f]
        else:
            self._meta = []

        # index
        if self.index_path.exists():
            self._index = faiss.read_index(str(self.index_path))
        else:
            self._index = self._create_index()

        # Safety: ensure sizes match
        if self._index.ntotal != len(self._meta):
            # Rebuild if mismatch
            texts = [m["text"] for m in self._meta]
            if texts:
                emb = self.embed(texts)
                self._index = self._create_index()
                self._index.add(emb)

            faiss.write_index(self._index, str(self.index_path))

    def persist(self):
        # write index
        faiss.write_index(self._index, str(self.index_path))
        # write meta
        with self.meta_path.open("w", encoding="utf-8") as f:
            for m in self._meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, batch_size=64, show_progress_bar=False)
        return _normalize(vecs.astype("float32"))

    def add(self, items: List[Dict[str, Any]]) -> int:
        """
        items: list of dicts {id?, text, metadata?}
        """
        texts = [it["text"] for it in items]
        emb = self.embed(texts)
        self._index.add(emb)

        # auto-id if missing
        for i, it in enumerate(items):
            if "id" not in it or not it["id"]:
                it["id"] = f"doc-{len(self._meta)+i+1}"
            if "metadata" not in it or it["metadata"] is None:
                it["metadata"] = {}
        self._meta.extend(items)
        self.persist()
        return len(items)

    def search(self, query: str, k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Tuple[int, float]]:
        if self._index is None or self._index.ntotal == 0:
            return []
        q = self.embed([query])
        max_fetch = self._index.ntotal
        target = min(max(k, 1), max_fetch)
        fetched = target
        matches: List[Tuple[int, float]] = []
        seen: Set[int] = set()

        while fetched <= max_fetch:
            scores, idxs = self._index.search(q, fetched)
            for idx_val, score_val in zip(idxs[0], scores[0]):
                idx_int = int(idx_val)
                if idx_int in seen:
                    continue
                seen.add(idx_int)
                meta = self._meta[idx_int]
                if filters and not _metadata_matches(meta, filters):
                    continue
                matches.append((idx_int, float(score_val)))
                if len(matches) >= min(k, max_fetch):
                    return matches[:k]
            if fetched == max_fetch:
                break
            fetched = min(max_fetch, fetched * 2)

        return matches[:k]

    def get_meta(self, idx: int) -> Dict[str, Any]:
        return self._meta[idx]
