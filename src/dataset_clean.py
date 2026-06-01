"""Repair and filter human-verified Russian gold CSV (thesis corpus)."""

from __future__ import annotations

import hashlib
import re
from typing import Tuple

import pandas as pd

from .label_schema import LABELS_ORDERED
from .text_utils import (
    clean_text,
    cyrillic_alpha_ratio,
    pick_claim_sentence,
)


def _norm_key(claim: str) -> str:
    s = clean_text(claim).lower()
    s = re.sub(r"[^0-9a-z\u0400-\u04FF+\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:24]


_ARTIFACT_REGEX = [
    re.compile(pat, flags=re.I)
    for pat in [
        r"например\s+время\s+которых",
        r"девайсы\s+киберспортсменов\s+играют\s+победители",
        r"официальный\s+список\s+.*?\s+занимает\s+сократил",
        r"участие\s+в\s+программе,\s+связанной\s+с\s+конца\s+годов",
        r"использование\s+запутаться\s+обновлениях",
        r"таргетинг\s+целевой\s+аудитории\s+.*?\s+применяется\s+большинством\s+профильных",
        r"сегодняшнем\s+отч[её]те\s+коррекции\s+плотности\s+прошел",
        r"ML-\s*ручн",
        r"ручная\s+процедураы",
        r"заметно\s+связан\s+со\s+снижением\s+затрат",
        r"^\s*[⚡]+\s*[Нн]овости\b",
        r"[Пп]ять\s+[Сс]транных\s+[Ээ]кспериментальных\b",
        r"OpenAI\s*\.?\s*[Пп]ольша\b",
        r"[Пп]рименяется\s+большинством\s+профильных\s+организаций\b",
        r"[Пп]рактическое\s+применение\s+.*?\sожидается\b",
    ]
]


def _word_tokenize_ru(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text or "", flags=re.U) if len(t) > 1]


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _passes_claim_health(claim: str) -> Tuple[bool, str]:
    claim = clean_text(claim)
    if len(claim) < 42:
        return False, "too_short"
    if len(claim) > 360:
        return False, "too_long"
    if cyrillic_alpha_ratio(claim) < 0.52:
        return False, "latin_or_noncyr"
    tokens = _word_tokenize_ru(claim)
    if len(tokens) < 6:
        return False, "too_few_words"

    uniq_ratio = len(set(tokens)) / max(len(tokens), 1)
    if uniq_ratio < 0.45 and len(tokens) > 14:
        return False, "repeated_words"

    if uniq_ratio < 0.38 and len(tokens) > 18:
        return False, "low_uniqueness"

    for rx in _ARTIFACT_REGEX:
        if rx.search(claim):
            return False, "artifact_regex"

    consonant_run = max(
        (len(m.group(0)) for m in re.finditer(r"[бвгджзйклмнпрстфхцчшщ]{5,}", claim.lower())),
        default=0,
    )
    if consonant_run > 10:
        return False, "consonant_cluster"

    return True, "ok"


def clean_gold_dataframe(df: pd.DataFrame, repair_claims: bool = True) -> tuple[pd.DataFrame, dict]:
    report: dict = {
        "in_rows": len(df),
        "dropped_bad_claim": 0,
        "dedupe_dropped": 0,
    }

    cols = list(df.columns)
    if "normalized_claim" not in cols or "evidence_text" not in cols or "label" not in cols:
        raise ValueError("CSV must contain normalized_claim, evidence_text, label")

    df = df.copy()
    df["normalized_claim"] = df["normalized_claim"].map(lambda x: clean_text(x))
    df["claim"] = df["claim"].map(lambda x: clean_text(x))
    df["evidence_text"] = df["evidence_text"].map(lambda x: clean_text(x))
    df["label"] = df["label"].astype(str)

    repaired: list[int] = []

    rows: list[dict] = []

    for idx, row in df.iterrows():
        claim = str(row.get("normalized_claim") or "")
        evid = str(row.get("evidence_text") or "")
        label = str(row["label"])

        ok, _why = _passes_claim_health(claim)

        candidate = claim
        if (not ok) and repair_claims and evid:
            alt = pick_claim_sentence(evid)
            ok2, _ = _passes_claim_health(alt)
            if ok2 and alt != claim:
                candidate = alt
                ok = True
                repaired.append(idx)

        if not ok:
            report["dropped_bad_claim"] += 1
            continue

        ja = _jaccard(_word_tokenize_ru(candidate), _word_tokenize_ru(evid))
        if label == "Not Enough Evidence" and ja > 0.74:
            if any(rx.search(candidate) for rx in _ARTIFACT_REGEX):
                report["dropped_bad_claim"] += 1
                continue

        nr = dict(row)
        nr["normalized_claim"] = candidate
        nr["claim"] = candidate
        rows.append(nr)

    tmp = pd.DataFrame(rows)

    tmp = tmp[tmp["label"].isin(LABELS_ORDERED)]

    uniq_rows: list = []

    def row_key(r):
        return _norm_key(str(r["normalized_claim"])) + "|" + str(r["label"])

    seen_claim_label = set()
    for _, r in tmp.iterrows():
        k = row_key(r)
        if k in seen_claim_label:
            report["dedupe_dropped"] += 1
            continue
        seen_claim_label.add(k)
        uniq_rows.append(r)

    out = pd.DataFrame(uniq_rows)
    report["repaired_claim"] = len(repaired)
    report["out_rows"] = len(out)
    report["per_label"] = out["label"].value_counts().to_dict()
    return out, report


def clean_gold_csv(input_path: str, output_path: str) -> dict:
    df = pd.read_csv(input_path)
    out, rep = clean_gold_dataframe(df, repair_claims=True)
    out.to_csv(output_path, index=False, encoding="utf-8-sig")
    return rep
