from typing import List
from .faiss_index import SentenceFaiss
from .models import RetrievalHit

def top_k_for_prompt(index: SentenceFaiss, prompt: str, k: int) -> List[RetrievalHit]:
    pairs = index.search(prompt, k=k)
    return [RetrievalHit(text=r.text, score=s, meta=r) for s, r in pairs]
