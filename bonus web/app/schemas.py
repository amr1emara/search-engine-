from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any

class IngestItem(BaseModel):
    text: str = Field(..., min_length=1)
    id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class IngestRequest(BaseModel):
    items: List[IngestItem]

class SplitOptions(BaseModel):
    chunk_size: int = Field(default=400, ge=50, le=2000)
    chunk_overlap: int = Field(default=50, ge=0)

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_lt_size(cls, v, values):
        chunk_size = values.get("chunk_size", 400)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v

class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    split: Optional[SplitOptions] = None

class SearchResponseHit(BaseModel):
    id: str
    score: float
    text: str
    metadata: Dict[str, Any] = {}

class SearchResponse(BaseModel):
    query: str
    k: int
    hits: List[SearchResponseHit]

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    filters: Optional[Dict[str, Any]] = None
