import re
from typing import List, Dict
from .models import SentenceRow, Citation, DocMeta

Q_RE = re.compile(r'\[Q(\d+)\]')

def build_quote_map(section_text: str, hits_in_order: List[str]) -> Dict[int, str]:
    # hits_in_order: the exact evidence strings fed to the model (quotes)
    mapping = {}
    for m in Q_RE.finditer(section_text):
        i = int(m.group(1))
        if 1 <= i <= len(hits_in_order):
            mapping[i] = hits_in_order[i-1]
    return mapping

def verify_and_citations(section_text: str, hits) -> List[Citation]:
    # hits is the list passed to write_section (RetrievalHit)
    citations: List[Citation] = []
    # Build array of exact quote texts in order
    quotes = [h.text for h in hits]
    qmap = build_quote_map(section_text, quotes)
    for idx, quote in qmap.items():
        h = hits[idx-1]
        # String match check (exact)
        ok = quote in h.text
        if not ok:
            # Allow trivial normalization (strip quotes/space)
            ok = quote.strip('" ').strip() == h.text.strip('" ').strip()
        if ok:
            citations.append(Citation(
                claim_sentence="",   # filled at formatter pass if you split
                quote_text=h.text,
                doc_title=h.meta.title,
                doi=h.meta.doi,
                url="",              # we don't carry url in SentenceRow; you can add it if needed
                page=h.meta.page,
                section=h.meta.section
            ))
    return citations
