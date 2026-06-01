"""Walton scheme classifier + CQ query phrases."""

from __future__ import annotations

import re
from typing import Dict, List

WALTON_PATTERNS = {
    "Argument from Expert Opinion": re.compile(
        r"\b(expert|scientist|research|institute|lab|professor|doctor)\b", re.I
    ),
    "Argument from Cause to Effect": re.compile(
        r"\b(cause|effect|because|lead|increase|decrease|impact|result)\b", re.I
    ),
    "Argument from Statistics": re.compile(
        r"(\d+\s*%|\d[\d\s,.]*\b(million|billion|percent)\b|statistics|survey|sample)\b", re.I
    ),
    "Argument from Analogy": re.compile(r"\b(analog|similar|like|compare)\b", re.I),
    "Practical Reasoning": re.compile(r"\b(should|must|goal|plan|recommend)\b", re.I),
    "Argument from Sign": re.compile(r"\b(sign|symptom|indicator|marker)\b", re.I),
}

RU_SUFFIX = re.compile(
    r"(\u0443\u0447[её]\u043d|\u044d\u043a\u0441\u043f\u0435\u0440\u0442|\u0438\u043d\u0441\u0442\u0438\u0442\u0443\u0442"
    r"|\u043b\u0430\u0431\u043e\u0440\u0430\u0442\u043e\u0440|\u043c\u0435\u0442\u043e\u0434|\u043c\u043e\u0434\u0435\u043b\u044c"
    r"|\u043f\u0440\u0438\u0447\u0438\u043d|\u0432\u043b\u0438\u044f\u0435\u0442|\u0434\u0430\u043d\u043d\u044b\u0435"
    r"|\u0441\u0442\u0430\u0442\u0438\u0441\u0442|\u0432\u044b\u0431\u043e\u0440\u043a|\u0430\u043d\u0430\u043b\u043e\u0433)"
    r"|(\d+\s*%|\d[\d\s,.]*\u043c\u043b\u043d|\u043c\u043b\u0440\u0434|\u0442\u044b\u0441)",
    re.I,
)


def classify_walton_scheme(claim_evidence_bundle: str) -> str:
    text = claim_evidence_bundle or ""
    primary = 0
    for sch, pat in WALTON_PATTERNS.items():
        primary += len(pat.findall(text))
    secondary = len(RU_SUFFIX.findall(text))
    score_expert = len(WALTON_PATTERNS["Argument from Expert Opinion"].findall(text)) * 2 + secondary
    score_stats = len(WALTON_PATTERNS["Argument from Statistics"].findall(text)) * 3 + secondary
    score_cause = len(WALTON_PATTERNS["Argument from Cause to Effect"].findall(text)) * 2 + secondary
    scores = [
        ("Argument from Statistics", score_stats),
        ("Argument from Cause to Effect", score_cause),
        ("Argument from Expert Opinion", score_expert),
        ("Argument from Analogy", len(WALTON_PATTERNS["Argument from Analogy"].findall(text))),
        ("Practical Reasoning", len(WALTON_PATTERNS["Practical Reasoning"].findall(text))),
        ("Argument from Sign", len(WALTON_PATTERNS["Argument from Sign"].findall(text))),
    ]
    best = max(scores, key=lambda x: x[1])
    if best[1] == 0 and primary == 0 and secondary == 0:
        return "Argument from Evidence"
    return best[0]


CRITICAL_QUESTIONS: Dict[str, List[str]] = {
    "Argument from Expert Opinion": [
        "Is the source competent in this exact domain?",
        "Is there independent replication?",
        "Do multiple authorities converge?",
    ],
    "Argument from Cause to Effect": [
        "Is causation established or only correlation?",
        "Are confounders controlled?",
        "Is the mechanism consistent with observations?",
    ],
    "Argument from Statistics": [
        "Is the sample/time window specified?",
        "Is the operational definition stable?",
        "Is the statistic interpreted neutrally?",
    ],
    "Argument from Analogy": ["Is the mapping between cases valid?", "What differences matter most?"],
    "Practical Reasoning": ["Is the goal-action link explicit?", "Were alternatives evaluated?"],
    "Argument from Sign": ["Could alternative states produce this sign?", "Is the indicator robust?"],
    "Argument from Evidence": [
        "Does retrieved text relate directly?",
        "Is context preserved?",
        "Is substantive evidence abundant?",
    ],
}


def cq_phrases_for_claim(claim: str, scheme_label: str) -> List[str]:
    qs = CRITICAL_QUESTIONS.get(scheme_label, CRITICAL_QUESTIONS["Argument from Evidence"])
    short = claim[:320]
    return [f"{short} | {q}" for q in qs[:3]]
