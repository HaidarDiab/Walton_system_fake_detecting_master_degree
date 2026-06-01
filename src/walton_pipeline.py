"""Full Walton+CQ-guided retrieval plus NLI rank aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nli_predictor import RussianNLI, probs_to_verdict_triplet
from .retrieval_bm25 import BM25Retriever
from .walton_schemes import classify_walton_scheme, cq_phrases_for_claim


@dataclass
class PipelineResult:
    predicted_label: str
    primary_label: str
    scheme: str
    nli_probs_per_rank: list[dict]
    retrieved_meta: list[dict]
    narrative: str


def build_retrieval_query(claim: str, raw_post: str) -> str:
    bundle = f"{claim} {raw_post}"
    scheme = classify_walton_scheme(bundle)
    cqs = cq_phrases_for_claim(claim, scheme)
    return " \n ".join([claim, raw_post[:800], *cqs])


def aggregate_ranked_nli(
    probs_list: list[dict],
    weights: list[float] | None = None,
) -> dict:
    if not probs_list:
        return {"label": "Not Enough Evidence", "probs": {"entailment": 0.33, "contradiction": 0.33, "neutral": 0.34}}
    if weights is None:
        weights = [1.0 / (1 + i * 0.35) for i in range(len(probs_list))]
    w = np.array(weights[: len(probs_list)], dtype=float)
    w = w / (w.sum() or 1.0)
    agg = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
    for wi, p in zip(w, probs_list):
        for k in agg:
            agg[k] += wi * float(p.get(k, 0.0))
    v = probs_to_verdict_triplet(agg)
    return {"label": v["label"], "probs": agg}


def run_walton_cqg_rag(
    claim: str,
    raw_post_context: str,
    retriever: BM25Retriever,
    nli: RussianNLI,
    top_k: int = 6,
) -> PipelineResult:
    scheme = classify_walton_scheme(f"{claim} {raw_post_context}")
    query = build_retrieval_query(claim, raw_post_context)
    hits = retriever.search(query, top_k=top_k)
    probs_rows = []

    evidences = []

    fallback_snippet = raw_post_context[:2400]

    ranked_meta = []

    for rank, meta in enumerate(hits):
        doc = meta.get("snippet") or meta.get("text") or ""
        evidences.append(doc)
        pr = nli.predict_proba(doc, claim)
        probs_rows.append(pr)
        ranked_meta.append({"rank": rank, "score": meta.get("retriever_score", 0.0), "url": meta.get("url", "")})

    if not probs_rows:
        pr = nli.predict_proba(fallback_snippet, claim)
        probs_rows = [pr]
        ranked_meta = [{"rank": 0, "score": 0.0, "url": "local_post_context"}]

    verdict = aggregate_ranked_nli(probs_rows)

    lead = (
        f"Scheme={scheme}; aggregated NLI entail={verdict['probs']['entailment']:.3f} "
        f"contradict={verdict['probs']['contradiction']:.3f} neutral={verdict['probs']['neutral']:.3f}."
    )
    narrative = lead + " Top ranks use decaying weights (1/(1+0.35*k))."

    return PipelineResult(
        predicted_label=verdict["label"],
        primary_label=verdict["label"],
        scheme=scheme,
        nli_probs_per_rank=probs_rows,
        retrieved_meta=ranked_meta,
        narrative=narrative,
    )
