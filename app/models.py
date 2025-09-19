# app/models.py
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class DocMeta(BaseModel):
    """
    Metadata for a discovered/downloaded paper.
    - `url` is the direct PDF URL (when available)
    - `path` is the local filesystem path after a successful download
    - `source` indicates which discovery source produced it (e.g., 'openalex', 'semanticscholar')
    """
    title: Optional[str] = None
    url: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    path: Optional[str] = None
    source: Optional[str] = None


class SentenceRow(BaseModel):
    """
    One extracted sentence with minimal context needed for citation.
    """
    text: str
    title: Optional[str] = None
    page: Optional[int] = None
    doi: Optional[str] = None
    # Optional index of the source document within the working set
    doc_index: Optional[int] = None
