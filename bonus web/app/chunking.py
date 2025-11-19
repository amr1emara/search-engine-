from typing import Iterable, List


def chunk_text(
    text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> List[str]:
    """
    Split text into word-based chunks with partial overlap to preserve context.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0
    step = chunk_size - chunk_overlap

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start += step

    return chunks


def chunk_iterable(texts: Iterable[str], chunk_size: int = 400, chunk_overlap: int = 50) -> List[str]:
    """
    Helper to chunk multiple documents and flatten the result.
    """
    all_chunks: List[str] = []
    for txt in texts:
        all_chunks.extend(chunk_text(txt, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
