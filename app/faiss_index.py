from typing import List, Tuple
import numpy as np, faiss
from .models import SentenceRow
from .llm import embed_texts

class SentenceFaiss:
    def __init__(self):
        self.index = None
        self.rows: List[SentenceRow] = []

    def build(self, sentences: List[SentenceRow], batch: int = 256):
        self.rows = sentences
        texts = [r.text for r in sentences]
        vecs = []
        for i in range(0, len(texts), batch):
            vecs.extend(embed_texts(texts[i:i+batch]))
        x = np.array(vecs, dtype="float32")
        dim = x.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        # normalize for cosine
        faiss.normalize_L2(x)
        self.index.add(x)

    def search(self, query: str, k: int = 8) -> List[Tuple[float, SentenceRow]]:
        [qv] = embed_texts([query])
        qx = np.array([qv], dtype="float32")
        faiss.normalize_L2(qx)
        scores, idxs = self.index.search(qx, k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            out.append((float(score), self.rows[int(idx)]))
        return out
