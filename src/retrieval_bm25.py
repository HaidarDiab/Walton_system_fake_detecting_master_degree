"""Sparse retrieval (BM25-style via sklearn Tfidf) over an evidence corpus."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class BM25Retriever:
    """Lightweight lexical retriever."""

    corpus_texts: list[str]
    metas: list[dict]

    def __post_init__(self) -> None:
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=None,
            sublinear_tf=True,
            lowercase=True,
        )
        self._mat = vec.fit_transform(self.corpus_texts)
        self.vec = vec

    def search(self, query: str, top_k: int = 8):
        """Return list of meta dicts enriched with retriever_score/snippet."""
        qv = self.vec.transform([query])
        scores = np.asarray(qv.dot(self._mat.T).todense())[0]
        idx = np.argsort(-scores)[:top_k]
        out = []
        for i in idx:
            meta = dict(self.metas[int(i)])
            meta["retriever_score"] = float(scores[int(i)])
            meta["snippet"] = self.corpus_texts[int(i)]
            out.append(meta)
        return out


def build_retriever_from_gold_csv(csv_path: Path) -> BM25Retriever:
    df = pd.read_csv(csv_path)
    texts = []
    metas = []
    for _, row in df.iterrows():
        ev = str(row.get("evidence_text") or "")
        if len(ev.strip()) < 40:
            continue
        texts.append(ev)
        metas.append({"url": row.get("source_url", ""), "record_id": row.get("record_id", "")})
    if not texts:
        raise ValueError("Retriever corpus empty.")
    return BM25Retriever(texts, metas)
