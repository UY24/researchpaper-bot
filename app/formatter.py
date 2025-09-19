# app/formatter.py
from __future__ import annotations

import re
from typing import Dict, List, Tuple, Optional

# Canonical order we want
SECTION_ORDER = [
    "Title",
    "Abstract",
    "Introduction",
    "Literature Review",
    "Methods",
    "Results",
    "Discussion",
    "Conclusion",
    "References",
]

# Map common aliases → canonical
ALIASES = {
    "executive summary": "Introduction",
    "background": "Introduction",
    "related work": "Literature Review",
    "method": "Methods",
    "methodology": "Methods",
    "approach": "Methods",
    "findings": "Results",
    "analysis": "Discussion",
    "analysis & implications": "Discussion",
    "limitations": "Discussion",
    "summary": "Conclusion",
}

# Section heading regex (## Heading). Allow #, ##, or ###.
HDR_RE = re.compile(r'^(#{1,3})\s*([A-Za-z][^\n#]{0,120})\s*$', re.M)

def _canonical_name(name: str) -> Optional[str]:
    n = (name or "").strip()
    n = re.sub(r'[^A-Za-z ]+', '', n).strip().lower()
    if not n:
        return None
    for s in SECTION_ORDER:
        if n == s.lower():
            return s
    return ALIASES.get(n, None)

def _split_sections(md: str) -> List[Tuple[str, str]]:
    """
    Split markdown by headings (#/##/###). Returns list of (heading_text, body).
    If content exists before the first heading, it’s treated as PREFACE.
    """
    parts = []
    last_pos = 0
    last_hdr = None
    for m in HDR_RE.finditer(md or ""):
        if last_hdr is None:
            pre_body = (md or "")[:m.start()].strip()
            if pre_body:
                parts.append(("PREFACE", pre_body))
        else:
            body = (md or "")[last_pos:m.start()].strip()
            parts.append((last_hdr, body))
        last_hdr = m.group(2).strip()
        last_pos = m.end()

    tail = (md or "")[last_pos:].strip()
    if last_hdr is None:
        if (md or "").strip():
            parts.append(("PREFACE", (md or "").strip()))
    else:
        parts.append((last_hdr, tail))

    return parts

def _merge_to_canonical(parts: List[Tuple[str, str]], topic: str | None) -> Dict[str, List[str]]:
    """Merge sections into canonical buckets. Duplicates get appended."""
    buckets: Dict[str, List[str]] = {s: [] for s in SECTION_ORDER}

    for hdr, body in parts:
        if not body.strip():
            continue
        if hdr == "PREFACE":
            # If the first line looks like a title (short, no period), use it as Title; rest to Intro
            lines = body.splitlines()
            if lines:
                first = lines[0].strip()
                if len(first) <= 120 and not first.endswith('.'):
                    if not buckets["Title"]:
                        buckets["Title"].append(first)
                    if len(lines) > 1:
                        buckets["Introduction"].append("\n".join(lines[1:]).strip())
                else:
                    buckets["Introduction"].append(body)
            else:
                buckets["Introduction"].append(body)
            continue

        canon = _canonical_name(hdr)
        if canon:
            buckets[canon].append(body)
        else:
            buckets["Discussion"].append(f"**{hdr}.**\n\n{body}")

    # Title fallback
    if not buckets["Title"]:
        buckets["Title"] = [topic.strip() if topic else "Untitled"]

    return buckets

def restyle_to_research_format(md: str, topic: str | None = None) -> str:
    """
    Normalize an LLM paper into a clean research-paper skeleton:
    - Merge duplicate/alias headings
    - Enforce canonical order
    - No trimming: length may exceed two pages
    - Only include sections that have content (except Title)
    """
    parts = _split_sections(md or "")
    buckets = _merge_to_canonical(parts, topic=topic)

    out_lines: List[str] = []
    # Title
    title = " ".join(buckets["Title"]).strip()
    out_lines.append(f"# {title or 'Untitled'}\n")

    # Ordered sections (include only if content exists)
    for sec in SECTION_ORDER[1:]:
        chunks = [c for c in (buckets.get(sec) or []) if c.strip()]
        if not chunks:
            continue

        if sec == "References":
            out_lines.append(f"## {sec}\n")
            refs_blob = "\n\n".join(chunks).strip()
            lines = [l.strip() for l in refs_blob.splitlines() if l.strip()]
            for l in lines:
                if re.match(r'^\-|\d+\.|\[\d+\]', l):
                    out_lines.append(l)
                else:
                    out_lines.append(f"- {l}")
            out_lines.append("")  # trailing newline
            continue

        body = "\n\n".join(chunks).strip()
        out_lines.append(f"## {sec}\n{body}\n")

    return ("\n".join(out_lines)).strip() + "\n"
