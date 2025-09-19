# app/downloader.py
from __future__ import annotations

import os
import re
import logging
from typing import List, Tuple, Dict, Any
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .models import DocMeta

logger = logging.getLogger("downloader")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "25"))
DOWNLOAD_DIR = Path(os.getenv("PDF_DIR", "data/pdfs")).resolve()
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Default denylist for tricky/paywalled hosts or hosts that often return HTML
DEFAULT_DENYLIST = {
    "link.springer.com",
    "www.tandfonline.com",
    "tandfonline.com",
    "www.sciencedirect.com",
    "sciencedirect.com",
    "onlinelibrary.wiley.com",
    "ieeexplore.ieee.org",
}
ENV_DENY = set([h.strip().lower() for h in os.getenv("DOWNLOAD_HOST_DENYLIST", "").split(",") if h.strip()])
HOST_DENYLIST = DEFAULT_DENYLIST | ENV_DENY

USER_AGENT = os.getenv(
    "HTTP_USER_AGENT",
    "AnswerThis-ResearchBot/1.0 (+https://answerthis.ai; contact: support@answerthis.ai)"
)

def _mk_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    return s

def _safe_name(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s.strip())[:120]
    return s or "file"

def _is_denied(url: str) -> bool:
    try:
        host = urlparse(url).hostname or ""
        return host.lower() in HOST_DENYLIST
    except Exception:
        return False

def _looks_like_pdf(r: requests.Response, url: str) -> bool:
    ct = (r.headers.get("Content-Type") or "").lower()
    if "application/pdf" in ct:
        return True
    # Some servers return octet-stream; allow if the URL looks like a pdf
    if "application/octet-stream" in ct and url.lower().endswith(".pdf"):
        return True
    return False

def download_papers(candidates: List[DocMeta]) -> Tuple[List[DocMeta], Dict[str, Any]]:
    """
    Try to download each candidate PDF.
    Returns (docs_success, download_report) — where docs_success have .path set.
    """
    session = _mk_session()

    successes: List[DocMeta] = []
    skipped: List[Dict[str, str]] = []
    failed: List[Dict[str, str]] = []

    for d in candidates:
        title = d.title or "Untitled"
        url = (d.url or "").strip()
        if not url:
            skipped.append({"title": title, "url": "", "reason": "no-url"})
            continue

        if _is_denied(url):
            skipped.append({"title": title, "url": url, "reason": "denylist-host"})
            logger.info("Skip denylisted host: %s", url)
            continue

        # GET the file (stream) and verify it's a PDF
        try:
            logger.info("Downloading PDF: %s", url)
            r = session.get(url, stream=True, timeout=HTTP_TIMEOUT)
        except requests.RequestException as e:
            failed.append({"title": title, "url": url, "reason": f"network:{e.__class__.__name__}"})
            logger.warning("Failed to fetch '%s' (%s): %s", title, url, e)
            continue

        if r.status_code != 200:
            skipped.append({"title": title, "url": url, "reason": f"http:{r.status_code}"})
            continue

        if not _looks_like_pdf(r, url):
            skipped.append({"title": title, "url": url, "reason": f"not-pdf:{r.headers.get('Content-Type','?')}"})
            continue

        fname = _safe_name(f"{title[:80]}.pdf")
        fpath = DOWNLOAD_DIR / fname

        try:
            with open(fpath, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        except Exception as e:
            failed.append({"title": title, "url": url, "reason": f"write-error:{e.__class__.__name__}"})
            logger.warning("Failed to write '%s' -> %s: %s", title, fpath, e)
            continue

        d.path = str(fpath)
        successes.append(d)

    report = {"success": successes_to_dict(successes), "skipped": skipped, "failed": failed}
    return successes, report

def successes_to_dict(docs: List[DocMeta]) -> List[Dict[str, str]]:
    out = []
    for d in docs:
        out.append({
            "title": d.title or "Untitled",
            "url": d.url or "",
            "year": str(d.year) if d.year else "",
            "doi": d.doi or "",
            "path": d.path or "",
            "source": getattr(d, "source", "") or "",
        })
    return out
