"""Text normalization + simple claim extractor for Russian."""

from __future__ import annotations

import html
import re
from typing import List

FACTUAL_HINT = re.compile(
    r"\d|%|isson|researcher|univ|publish|detect|show|science"
    r"|neuro|compan|method|model|algorithm|explain",
    flags=re.I,
)


def clean_text(raw: object) -> str:
    if raw is None:
        return ""
    s = html.unescape(str(raw))
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+", " ", s)
    s = s.replace("\xa0", " ").replace("\u200b", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def cyrillic_alpha_ratio(text: str) -> float:
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", text or "")
    if not letters:
        return 0.0
    return len(re.findall(r"[А-Яа-яЁё]", text)) / len(letters)


def split_sentences_fallback(text: str) -> List[str]:
    txt = clean_text(text)
    if not txt:
        return []
    dots = ["т.д.", "т.п.", "т.е.", "т.к."]
    prot = txt
    for d in dots:
        prot = prot.replace(d, d.replace(".", "<DOT>"))
    parts = re.split(r"(?<=[.!?])\s+", prot)
    out = []
    for p in parts:
        q = p.replace("<DOT>", ".").strip()
        if len(q) >= 42:
            out.append(q)
    return out


try:
    from razdel import sentenize

    _HAS_RAZDEL = True
except ImportError:
    _HAS_RAZDEL = False


def split_sentences_ru(text: str) -> List[str]:
    txt = clean_text(text)
    if not txt:
        return []
    if _HAS_RAZDEL:
        parts = [s.text.strip() for s in sentenize(txt)]
        return [s for s in parts if len(s) >= 35]
    return split_sentences_fallback(txt)


RU_FACTUAL_HINT = re.compile(
    "\u0438\u0441\u0441\u043b\u0435\u0434\u043e|\u0443\u0447\u0451\u043d"
    "|\u0443\u0447\u0435\u043d|\u0441\u043e\u043e\u0431\u0449\u0438\u043b|\u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0438\u043b|\u043f\u043e\u043a\u0430\u0437\u0430\u043b"
    "|\u043d\u0435\u0439\u0440\u043e\u0441\u0435\u0442|\u043c\u043e\u0434\u0435\u043b\u044c|\u043c\u0435\u0442\u043e\u0434|\u0430\u043b\u0433\u043e\u0440\u0438\u0442\u043c",
    flags=re.I,
)


def pick_claim_sentence(full_post_or_evidence: str) -> str:
    sents = split_sentences_ru(full_post_or_evidence)
    if not sents:
        s = clean_text(full_post_or_evidence)
        return (s[:400] + "\u2026") if len(s) > 400 else s
    ranked: List[tuple[float, str]] = []
    for sent in sents:
        score = 0.0
        if RU_FACTUAL_HINT.search(sent) or FACTUAL_HINT.search(sent):
            score += 2.5
        if re.search(r"\d", sent):
            score += 0.9
        if 70 <= len(sent) <= 240:
            score += 0.7
        if "?" in sent or "!" in sent:
            score -= 0.4
        ranked.append((score, sent))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked[0][1]
