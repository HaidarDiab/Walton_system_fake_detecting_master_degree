"""Plots for thesis-style inspection of decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np


def bar_probabilities_png(
    probs: Sequence[float],
    labels: Iterable[str],
    title: str,
    out_png: Path,
) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(labels))
    plt.figure(figsize=(8.4, 4.8))
    plt.bar(x, np.asarray(list(probs), dtype=float))
    plt.xticks(x, list(labels), rotation=18)
    plt.ylim(0, 1.05)
    plt.ylabel("Confidence")
    plt.title(title[:180])
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()
    return out_png


def nli_three_way_bar(entailment: float, contradiction: float, neutral: float, out_png: Path) -> Path:
    return bar_probabilities_png([entailment, contradiction, neutral], ["Entail", "Contradict", "Neutral"], "NLI", out_png)


def classical_top_feats_from_lr(
    model_tuple,
    text_bench: str,
    top_k: int = 12,
) -> list[tuple[str, float]]:
    """If pipeline is logistic TF-IDF, show signed contribution proxy for predicted class."""

    clf = getattr(model_tuple, "named_steps", None)
    if clf is None or "clf" not in clf or "vect" not in clf:
        return []

    vect = clf["vect"]
    lr_model = clf["clf"]

    xf = vect.transform(np.array([text_bench])).tocsr()
    names = vect.get_feature_names_out()
    if not hasattr(lr_model, "coef_"):
        return []

    probs = lr_model.predict_proba(xf)
    cid = int(probs.argmax(axis=1)[0])

    contrib = xf.multiply(lr_model.coef_[cid]).toarray()[0]

    nz = contrib.nonzero()[0][: top_k * 6]
    pairs = [(names[int(i)], float(contrib[int(i)])) for i in nz]

    pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    return pairs[:top_k]
