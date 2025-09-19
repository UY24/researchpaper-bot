# app/discovery.py
from __future__ import annotations

import os
import logging
from typing import List, Dict, Any
from urllib.parse import quote_plus

import requests

from .models import DocMeta

logger = logging.getLogger("discovery")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "20"))
OPENALEX_MAX = int(os.getenv("OPENALEX_MAX", "12"))
S2_MAX = int(os.getenv("S2_MAX", "12"))

HEADERS = {
    "User-Agent": os.getenv(
        "HTTP_USER_AGENT",
        "AnswerThis-ResearchBot/1.0 (+https://answerthis.ai; contact: support@answerthis.ai)"
    )
}

def _get_json(url: str) -> Dict[str, Any] | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=HTTP_TIMEOUT)
        if r.status_code == 200:
            return r.json()
        logger.warning("discovery GET %s -> %s", url, r.status_code)
    except Exception as e:
        logger.warning("discovery GET %s error: %s", url, e)
    return None


def _openalex(topic: str, want: int) -> List[DocMeta]:
    """
    Use OpenAlex (internally backed by Unpaywall) and keep only OA entries
    with a direct PDF url in best_oa_location.
    """
    q = quote_plus(topic)
    # Sort by relevance first; fall back to citations if needed
    url = (
        f"https://api.openalex.org/works"
        f"?search={q}"
        f"&filter=is_oa:true,primary_location.source.type:journal|repository|publisher"
        f"&per_page={min(OPENALEX_MAX, max(want*2, want+3))}"
        f"&sort=relevance_score:desc"
    )
    data = _get_json(url) or {}
    results = data.get("results", []) or []

    out: List[DocMeta] = []
    seen_urls: set[str] = set()

    for w in results:
        # Prefer best_oa_location.pdf_url/url
        best = (w.get("best_oa_location") or {}) if isinstance(w, dict) else {}
        pdf = best.get("pdf_url") or best.get("url_for_pdf") or ""
        url2 = best.get("url") or ""
        # some records have only URL (still often a direct PDF)
        pdf_url = pdf or url2
        if not pdf_url:
            continue

        title = (w.get("title") or "").strip() or "Untitled"
        biblio = w.get("biblio") or {}
        year = (biblio.get("year") or w.get("publication_year") or None)
        ids = w.get("ids") or {}
        doi = ids.get("doi") or None

        # de-dup on final URL
        if pdf_url in seen_urls:
            continue
        seen_urls.add(pdf_url)

        out.append(DocMeta(title=title, url=pdf_url, year=year, doi=doi, path=None, source="openalex"))
        if len(out) >= want:
            break

    logger.info("OpenAlex yielded %d OA pdf candidates", len(out))
    return out


def _semantic_scholar(topic: str, want: int) -> List[DocMeta]:
    """
    Fallback: Semantic Scholar Graph API (openAccessPdf.url).
    """
    q = quote_plus(topic)
    url = (
        "https://api.semanticscholar.org/graph/v1/paper/search"
        f"?query={q}&limit={min(S2_MAX, max(want*2, want+5))}"
        "&fields=title,year,openAccessPdf,externalIds,url"
    )
    data = _get_json(url) or {}
    results = data.get("data", []) or []

    out: List[DocMeta] = []
    seen_urls: set[str] = set()

    for p in results:
        oap = p.get("openAccessPdf") or {}
        pdf_url = oap.get("url") or ""
        if not pdf_url:
            continue

        title = (p.get("title") or "").strip() or "Untitled"
        year = p.get("year") or None
        ext = p.get("externalIds") or {}
        doi = ext.get("DOI") or None

        if pdf_url in seen_urls:
            continue
        seen_urls.add(pdf_url)

        out.append(DocMeta(title=title, url=pdf_url, year=year, doi=doi, path=None, source="semanticscholar"))
        if len(out) >= want:
            break

    logger.info("Semantic Scholar yielded %d OA pdf candidates", len(out))
    return out


def discover_papers(topic: str, max_results: int = 5) -> List[DocMeta]:
    """
    OA-first discovery: try OpenAlex (Unpaywall) for direct PDFs,
    then fallback to Semantic Scholar for openAccessPdf urls.
    """
    max_results = max(1, min(int(max_results), 25))
    out: List[DocMeta] = []

    # 1) OpenAlex (primary)
    out.extend(_openalex(topic, max_results))

    # 2) Semantic Scholar (fallback if still short)
    if len(out) < max_results:
        need = max_results - len(out)
        s2 = _semantic_scholar(topic, need)
        # Avoid duplicates
        have = {d.url for d in out}
        for d in s2:
            if d.url not in have:
                out.append(d)
                if len(out) >= max_results:
                    break

    return out[:max_results]
