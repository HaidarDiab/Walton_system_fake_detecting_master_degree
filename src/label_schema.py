"""Unified label schema (thesis)."""

LABELS_ORDERED = ["Supported", "Refuted", "Not Enough Evidence"]
LABEL_TO_ID = {l: i for i, l in enumerate(LABELS_ORDERED)}
ID_TO_LABEL = {i: l for l, i in LABEL_TO_ID.items()}

VERDICT_HEADLINE_EN: dict[str, str] = {
    "Supported": "Supported",
    "Refuted": "Refuted",
    "Not Enough Evidence": "Not enough evidence",
}

VERDICT_HEADLINE_RU: dict[str, str] = {
    "Supported": "Подтверждается имеющимися данными",
    "Refuted": "Противоречит имеющимся данным",
    "Not Enough Evidence": "Недостаточно оснований для вывода",
}

VERDICT_SUMMARY_EN: dict[str, str] = {
    "Supported": (
        "The combined models lean toward consistency: the singled-out claim aligns with "
        "the post text treated as evidence more than toward clear contradiction."
    ),
    "Refuted": (
        "The combined models lean toward contradiction: the text used as context "
        "suggests inconsistency with the claim more than clear support "
        "(this is not proof the claim is false in the real world)."
    ),
    "Not Enough Evidence": (
        "The models do not see a confident link either way between the claim and "
        "the analysed text snippets."
    ),
}

VERDICT_SUMMARY_RU: dict[str, str] = {
    "Supported": (
        "Сводная оценка моделей склоняется к согласованности: выделенное утверждение лучше "
        "стыкуется с использованным фрагментом поста, чем выглядит явно опровергнутым."
    ),
    "Refuted": (
        "Сводная оценка моделей склоняется к противоречию: контекст, взятый из поста, больше "
        "говорит о несовместимости с утверждением, чем о поддержке "
        "(это не доказательство ложности в реальности)."
    ),
    "Not Enough Evidence": (
        "Модели не видят надёжной связи между утверждением и проанализированными фрагментами ни в одну сторону."
    ),
}
