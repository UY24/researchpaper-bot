import os
from typing import List, Dict
from .llm import chat
from .retrieval import top_k_for_prompt
from .models import SentenceRow, RetrievalHit

TARGET_WORDS = int(os.getenv("TARGET_WORDS","1100"))
TOPK = int(os.getenv("TOPK_SENTENCES_PER_SECTION","12"))

OUTLINE_SYS = (
    "You are a research planner. Create a clear outline for a two-page paper about the given topic. "
    "Return exactly these headings: Abstract, Introduction, Methods/Approaches, Results/Findings, Discussion, Limitations, Conclusion."
)

WRITE_SYS = (
    "You are writing a two-page research-style paper. RULE: No factual sentence without an exact quote.\n"
    "You will be given candidate evidence sentences (verbatim) for this section. "
    "Every factual sentence you write must be immediately followed by a quoted sentence in quotation marks, "
    "like this: The transformer architecture scales well. \"Transformers scale effectively across tasks.\" [Q1]\n"
    "Use [Q1], [Q2], ... to tag quotes in order, and keep the quotes EXACTLY as provided (no edits). "
    "Do not fabricate quotes. If evidence is insufficient, write cautiously and say what's missing.\n"
    f"Target total paper length ≈ {TARGET_WORDS} words; keep this section proportional."
)

def plan_outline(topic: str) -> List[str]:
    txt = chat([{"role":"user","content": f"Topic: {topic}\nReturn the headings only."}], system=OUTLINE_SYS, model="gpt-4o-mini")
    # Naive extraction; headings known:
    return ["Abstract","Introduction","Methods/Approaches","Results/Findings","Discussion","Limitations","Conclusion"]

def collect_evidence(index, heading: str, topic: str) -> List[RetrievalHit]:
    q = f"{topic} — {heading}"
    return top_k_for_prompt(index, q, k=TOPK)

def write_section(heading: str, topic: str, hits: List[RetrievalHit]) -> str:
    evidence_block = []
    for i, h in enumerate(hits, start=1):
        evidence_block.append(f"[Q{i}] {h.meta.title} — p.{h.meta.page} — {h.meta.section}\n\"{h.text}\"")
    content = (
        f"Topic: {topic}\nSection: {heading}\n"
        "Evidence sentences (use as quotes in order with [Q#]):\n" + "\n".join(evidence_block)
    )
    return chat([{"role":"user","content":content}], system=WRITE_SYS, model="o4-mini", reasoning_effort="medium")
