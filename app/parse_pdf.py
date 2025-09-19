# app/parse_pdf.py
from __future__ import annotations

import os
import re
import io
import logging
from typing import List, Optional, Tuple
from pathlib import Path

import requests

from .models import DocMeta, SentenceRow

logger = logging.getLogger("parse_pdf")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

GROBID_URL = os.getenv("GROBID_URL", "").strip()

# ---------- Sentence splitting (no NLTK, safe regex) ----------

# Simple set of common abbreviations to reduce false splits.
_ABBR = {
    "e.g", "i.e", "vs", "mr", "mrs", "dr", "prof", "inc", "ltd", "jr", "sr",
    "no", "vol", "fig", "eq", "al", "eds", "et", "pp", "rev", "dept",
}

# Split on end punctuation followed by whitespace and a plausible sentence start.
# This uses a fixed-width lookbehind and won't trigger the "fixed-width" error.
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(“\"'])")

def _should_merge(prev: str) -> bool:
    """
    Heuristic: if previous chunk ends with an abbreviation like 'e.g.' or 'Fig.' don't split.
    """
    prev = prev.strip()
    if not prev:
        return False
    # Grab the token before the final period
    m = re.search(r"([A-Za-z]{1,6})\.\s*$", prev)
    if not m:
        return False
    token = m.group(1).lower()
    return token in _ABBR

def _normalize_newlines(text: str) -> str:
    if not text:
        return ""
    # Join hyphenated breaks: "infra-\nstructure" -> "infrastructure"
    t = re.sub(r"-\n(?=\w)", "", text)
    # Replace single newlines between words with space
    t = re.sub(r"(?<=\w)\n(?=\w)", " ", t)
    # Collapse 3+ newlines to two
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t

def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using regex + abbreviation merge.
    """
    text = (text or "").strip()
    if not text:
        return []
    text = _normalize_newlines(text)

    parts = SENT_SPLIT_RE.split(text)
    if len(parts) <= 1:
        # No splits found, return as a single sentence if it's non-trivial
        return [text] if len(text) > 20 else []

    out: List[str] = []
    buf = parts[0]
    for nxt in parts[1:]:
        # If previous looks like an abbreviation ending, merge.
        if _should_merge(buf):
            buf = f"{buf} {nxt}"
        else:
            out.append(buf.strip())
            buf = nxt
    if buf.strip():
        out.append(buf.strip())

    # Filter very short fragments
    out = [s.strip() for s in out if len(s.strip()) >= 20]
    return out


# ---------- GROBID parsing (optional) ----------

def grobid_available() -> bool:
    if not GROBID_URL:
        return False
    try:
        r = requests.get(f"{GROBID_URL}/api/isalive", timeout=5)
        return r.status_code == 200
    except Exception:
        return False

def parse_with_grobid(doc: DocMeta) -> List[SentenceRow]:
    """
    Send PDF to GROBID /api/processFulltextDocument and parse the TEI XML for text content.
    Returns SentenceRow list; if anything fails, returns [] (safe fallback).
    """
    if not (doc and doc.path and Path(doc.path).exists()):
        return []
    if not grobid_available():
        return []

    try:
        with open(doc.path, "rb") as f:
            files = {"input": (Path(doc.path).name, f, "application/pdf")}
            data = {"consolidateCitations": "1", "includeRawCitations": "0", "teiCoordinates": "persName"}
            r = requests.post(f"{GROBID_URL}/api/processFulltextDocument", files=files, data=data, timeout=120)
        if r.status_code != 200:
            logger.warning("GROBID returned HTTP %s for %s", r.status_code, doc.title or doc.path)
            return []
        tei = r.text or ""
    except Exception as e:
        logger.warning("GROBID error %s for %s: %s", type(e).__name__, doc.title or doc.path, e)
        return []

    # Very lightweight TEI text extraction without lxml (avoid hard dependency).
    # We'll strip tags and keep paragraph text. This is crude but works well enough.
    try:
        # Remove tags, keep text
        text = re.sub(r"<[^>]+>", " ", tei)
        text = re.sub(r"\s+", " ", text).strip()
        if not text or len(text) < 100:
            return []
        sents = split_into_sentences(text)
        title = doc.title or "Source"
        out = [SentenceRow(text=s, title=title, page=None, doi=doc.doi) for s in sents]
        return out
    except Exception as e:
        logger.warning("TEI parse error %s for %s: %s", type(e).__name__, doc.title or doc.path, e)
        return []


# ---------- PyMuPDF parsing ----------

def parse_with_pymupdf(doc: DocMeta) -> List[SentenceRow]:
    """
    Extract text per page with PyMuPDF (fitz) and split to sentences.
    """
    if not (doc and doc.path and Path(doc.path).exists()):
        return []
    try:
        import fitz  # PyMuPDF
    except Exception as e:
        logger.warning("PyMuPDF not available: %s", e)
        return []

    rows: List[SentenceRow] = []
    try:
        with fitz.open(doc.path) as pdf:
            for i, page in enumerate(pdf, start=1):
                # Use 'text' extraction; 'blocks' can be used for more structure if needed
                txt = page.get_text("text") or ""
                txt = txt.strip()
                if not txt:
                    # Try a more aggressive mode
                    txt = page.get_text() or ""
                txt = txt.strip()
                if not txt:
                    continue

                # Normalize and split
                sents = split_into_sentences(txt)
                if not sents:
                    # As a fallback, split by line blocks if sentences failed
                    blocks = [b for b in (page.get_text("blocks") or []) if len(b) >= 5]
                    block_texts = []
                    for b in blocks:
                        block_texts.append((b[4] or "").strip())
                    joined = " ".join(block_texts).strip()
                    sents = split_into_sentences(joined)

                title = doc.title or "Source"
                for s in sents:
                    rows.append(SentenceRow(text=s, title=title, page=i, doi=doc.doi))
    except Exception as e:
        logger.warning("PyMuPDF parse error %s for %s: %s", type(e).__name__, doc.title or doc.path, e)
        return []

    return rows


# ---------- pdfminer (optional fallback) ----------

def parse_with_pdfminer(doc: DocMeta) -> List[SentenceRow]:
    """
    If installed, pdfminer.six can extract text from some PDFs PyMuPDF struggles with.
    """
    if not (doc and doc.path and Path(doc.path).exists()):
        return []
    try:
        from pdfminer.high_level import extract_text
    except Exception as e:
        logger.info("pdfminer.six not installed; skipping fallback.")
        return []

    try:
        text = extract_text(doc.path) or ""
        text = text.strip()
        if not text or len(text) < 40:
            return []
        sents = split_into_sentences(text)
        title = doc.title or "Source"
        return [SentenceRow(text=s, title=title, page=None, doi=doc.doi) for s in sents]
    except Exception as e:
        logger.warning("pdfminer parse error %s for %s: %s", type(e).__name__, doc.title or doc.path, e)
        return []


# ---------- Public: parse_docs ----------

def parse_docs(docs: List[DocMeta]) -> List[SentenceRow]:
    """
    Try (in order):
      1) GROBID (if configured and alive)
      2) PyMuPDF
      3) pdfminer.six (optional)
    Aggregate sentences across all docs; return the combined list.
    """
    all_rows: List[SentenceRow] = []
    for d in docs:
        rows: List[SentenceRow] = []

        # 1) GROBID (optional)
        if GROBID_URL:
            g_rows = parse_with_grobid(d)
            if g_rows:
                rows = g_rows

        # 2) PyMuPDF fallback if GROBID empty
        if not rows:
            p_rows = parse_with_pymupdf(d)
            if p_rows:
                rows = p_rows

        # 3) pdfminer fallback if still empty
        if not rows:
            m_rows = parse_with_pdfminer(d)
            if m_rows:
                rows = m_rows

        if rows:
            all_rows.extend(rows)
        else:
            logger.warning("No extractable text for: %s", d.title or d.url or d.path)

    return all_rows
