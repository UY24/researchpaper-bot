# app/api.py
from __future__ import annotations

import os
import json
import logging
from typing import List, Dict, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .discovery import discover_papers
from .downloader import download_papers
from .parse_pdf import parse_docs
from .llm import embed_texts, chat
from .formatter import restyle_to_research_format
from .models import DocMeta, SentenceRow

api = FastAPI(title="Research Paper Generator")
logger = logging.getLogger("api")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

# ---------- Config knobs (env) ----------
DEFAULT_MAX_PAPERS = int(os.getenv("DISCOVERY_MAX_PAPERS", "5"))
K_PER_SECTION = int(os.getenv("K_PER_SECTION", "6"))  # sentences retrieved per section

MAX_SENTENCES = int(os.getenv("MAX_SENTENCES", "6000"))          # cap before embedding
SENTENCE_CHAR_MAX = int(os.getenv("SENTENCE_CHAR_MAX", "800"))   # truncate long sentences
MIN_SENTENCE_LEN = int(os.getenv("MIN_SENTENCE_LEN", "20"))      # drop very short fragments

CANON_SECTIONS = [
    "Abstract",
    "Introduction",
    "Literature Review",
    "Methods",
    "Results",
    "Discussion",
    "Conclusion",
    "References",
]

# ---------- Schemas ----------
class GenerateIn(BaseModel):
    topic: str
    max_papers: int | None = None
    k_per_section: int | None = None

class GenerateOut(BaseModel):
    paper: str
    papers_used: List[str]
    stats: Dict[str, int] | None = None
    download_report: Dict[str, object] | None = None


# ---------- Helpers ----------
def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n

def _preprocess_sentences(rows: List[SentenceRow]) -> List[SentenceRow]:
    """
    Dedupe, clamp length, filter short, cap total count to keep embedding requests under token limits.
    """
    seen: set[str] = set()
    out: List[SentenceRow] = []
    for s in rows:
        txt = (s.text or "").strip()
        if not txt:
            continue
        if len(txt) < MIN_SENTENCE_LEN:
            continue
        if len(txt) > SENTENCE_CHAR_MAX:
            txt = txt[:SENTENCE_CHAR_MAX]
        key = txt
        if key in seen:
            continue
        seen.add(key)
        # Replace text with clamped version
        out.append(SentenceRow(text=txt, title=s.title, page=s.page, doi=s.doi, doc_index=s.doc_index))
        if len(out) >= MAX_SENTENCES:
            break
    return out

def _build_vector_store(sentences: List[SentenceRow]) -> Tuple[np.ndarray, List[SentenceRow]]:
    clean_rows = _preprocess_sentences(sentences)
    if not clean_rows:
        raise HTTPException(400, "No usable text after preprocessing (all sentences were empty/too short).")

    texts = [s.text for s in clean_rows]
    vecs = np.array(embed_texts(texts), dtype=np.float32)
    vecs = _norm(vecs)
    return vecs, clean_rows

def _search(vecs: np.ndarray, rows: List[SentenceRow], query: str, top_k: int) -> List[SentenceRow]:
    [q] = embed_texts([query])
    q = np.array(q, dtype=np.float32).reshape(1, -1)
    q = _norm(q)
    sims = (vecs @ q.T).ravel()
    idx = sims.argsort()[-top_k:][::-1]
    seen = set()
    results: List[SentenceRow] = []
    for i in idx:
        s = rows[i]
        key = s.text.strip()
        if key in seen:
            continue
        seen.add(key)
        results.append(s)
    return results

def _mk_cite(s: SentenceRow) -> str:
    page = s.page if s.page else 1
    t = (s.title or "Source").strip()
    return f'“{s.text.strip()}” [{t}, p.{page}]'

def _build_context(topic: str,
                   sections: List[str],
                   vecs: np.ndarray,
                   rows: List[SentenceRow],
                   k_per_section: int) -> tuple[str, Dict[str, int]]:
    lines: List[str] = []
    counts: Dict[str, int] = {}
    for sec in sections:
        if sec == "References":
            continue
        q = f"{topic} — {sec} — academic evidence with statistics and market context if relevant"
        hits = _search(vecs, rows, q, top_k=k_per_section)
        counts[sec] = len(hits)
        if hits:
            lines.append(f"### {sec} evidence")
            for h in hits:
                lines.append(f"- {_mk_cite(h)}")
            lines.append("")
    return "\n".join(lines).strip(), counts

def _mk_references(docs: List[DocMeta]) -> str:
    out: List[str] = []
    for d in docs:
        title = d.title or d.doi or "Untitled"
        url = d.url or ""
        year = f" ({d.year})" if d.year else ""
        if url:
            out.append(f"- {title}{year}. {url}")
        else:
            out.append(f"- {title}{year}.")
    return "\n".join(out)


# ---------- Prompts (flex length) ----------
PAPER_SYS_FLEX = (
    "You are writing a research paper in Markdown with academic tone and clear structure.\n"
    "Required sections in this exact order:\n"
    "Title (as H1)\n"
    "Abstract (H2)\n"
    "Introduction (H2)\n"
    "Literature Review (H2)\n"
    "Methods (H2)\n"
    "Results (H2)\n"
    "Discussion (H2)\n"
    "Conclusion (H2)\n"
    "References (H2)\n\n"
    "CRITICAL RULES:\n"
    "- Use ONLY the provided evidence quotes for factual claims; include them verbatim and follow each with its citation like [Title, p.X].\n"
    "- You may add glue text for flow, but do NOT invent new facts.\n"
    "- Length should be at least ~900 words (≈2 pages) and may be longer.\n"
    "- References must list the cited papers.\n"
)

PAPER_USER_PROMPT = (
    "Topic: {topic}\n\n"
    "Below are sentence-level evidence quotes grouped by section. "
    "Use ONLY these quotes as the factual basis; paraphrase only for transitions.\n\n"
    "Evidence:\n{evidence}\n\n"
    "References (sources you may cite):\n{refs}\n\n"
    "Write the paper now, following the required section order and citation style."
)


# ---------- Routes ----------
@api.get("/health")
def health():
    return {"ok": True}

@api.post("/generate", response_model=GenerateOut)
def generate(payload: GenerateIn):
    topic = (payload.topic or "").strip()
    if not topic:
        raise HTTPException(400, "Topic is required.")

    max_papers = int(payload.max_papers or DEFAULT_MAX_PAPERS)
    k_per_section = int(payload.k_per_section or K_PER_SECTION)

    # 1) Discover OA PDFs
    recs = discover_papers(topic, max_results=max_papers)
    if not recs:
        raise HTTPException(400, "No open-access PDFs found for this topic. Try a more research-oriented phrasing.")

    # 2) Download PDFs with robust session + denylist
    docs, report = download_papers(recs)
    if not docs:
        raise HTTPException(400, f"Could not download any PDFs. Report: {report}")

    # 3) Parse PDFs → sentence rows (GROBID if enabled; fallback to PyMuPDF/pdfminer)
    sentences: List[SentenceRow] = parse_docs(docs)
    if not sentences:
        raise HTTPException(400, "No text could be extracted from the downloaded PDFs.")

    # 4) Build local vector store (with preprocessing to cap size)
    vecs, rows = _build_vector_store(sentences)

    # 5) Retrieve quotes per canonical section
    evidence_md, counts = _build_context(topic, CANON_SECTIONS, vecs, rows, k_per_section=k_per_section)

    # 6) Compose paper with exact sentence-level citations
    refs_md = _mk_references(docs)
    user = PAPER_USER_PROMPT.format(topic=topic, evidence=evidence_md, refs=refs_md)
    raw_md = chat([{"role": "user", "content": user}], system=PAPER_SYS_FLEX, model=os.getenv("OPENAI_MODEL"))

    # 7) Normalize headings only (no trimming)
    paper_md = restyle_to_research_format(raw_md, topic=topic)

    return GenerateOut(
        paper=paper_md,
        papers_used=[d.title or (d.doi or "Untitled") for d in docs],
        stats={"sections_with_quotes": sum(1 for k, v in counts.items() if v > 0),
               "sentences_indexed": len(rows)},
        download_report=report,
    )
