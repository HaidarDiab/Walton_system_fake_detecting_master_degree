"""Russian NLI over claim / evidence premise-hypothesis pairing."""

from __future__ import annotations

from typing import Dict

import numpy as np


class RussianNLI:
    """Wraps transformers three-way entailment classifier."""

    def __init__(self, model_name: str = "cointegrated/rubert-base-cased-nli-threeway", device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}

    def predict_proba(self, evidence: str, claim: str) -> Dict[str, float]:
        enc = self.tokenizer(
            evidence,
            claim,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            logits = self.model(**enc).logits[0]
            probs = self.torch.softmax(logits, dim=-1).cpu().numpy()

        aggregated = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
        for idx, weight in enumerate(probs):
            name = self.id2label.get(idx, str(idx))
            if "entail" in name:
                aggregated["entailment"] += float(weight)
            elif "contr" in name:
                aggregated["contradiction"] += float(weight)
            elif "neutral" in name:
                aggregated["neutral"] += float(weight)
            else:
                aggregated["neutral"] += float(weight)
        ssum = sum(aggregated.values()) or 1.0
        return {k: v / ssum for k, v in aggregated.items()}


def probs_to_verdict_triplet(probs: Dict[str, float]) -> Dict[str, str]:
    entail, contr, neut = probs["entailment"], probs["contradiction"], probs["neutral"]
    if entail >= contr and entail >= neut:
        return {"label": "Supported", "raw": "entailment"}
    if contr >= entail and contr >= neut:
        return {"label": "Refuted", "raw": "contradiction"}
    return {"label": "Not Enough Evidence", "raw": "neutral"}
