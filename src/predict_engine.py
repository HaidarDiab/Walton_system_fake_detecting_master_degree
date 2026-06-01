"""End-user orchestration loading saved TF-IDF, RuBERT head, corpus retriever & NLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .classical_baselines import combine_claim_evidence, load_classical_model
from .env_paths import default_evidence_corpus_csv
from .explain_viz import bar_probabilities_png
from .label_schema import (
    LABELS_ORDERED,
    VERDICT_HEADLINE_EN,
    VERDICT_HEADLINE_RU,
    VERDICT_SUMMARY_EN,
    VERDICT_SUMMARY_RU,
)
from .nli_predictor import RussianNLI
from .nn_train import neural_predict_one
from .retrieval_bm25 import build_retriever_from_gold_csv
from .text_utils import pick_claim_sentence
from .walton_pipeline import aggregate_ranked_nli, build_retrieval_query


def _mean_probs(entries: list[np.ndarray]) -> np.ndarray:
    arr = np.vstack(entries)
    return arr.mean(axis=0)


def _label_if_ok(section: dict | None, key: str = "label") -> str | None:
    if not isinstance(section, dict):
        return None
    if "error" in section:
        return None
    lab = section.get(key)
    return str(lab) if lab else None


def _confidence_breakdown(probs: list[float]) -> dict:
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != len(LABELS_ORDERED):
        return {}
    idx = np.argsort(arr)[::-1]
    top_i = int(idx[0])
    top_p = float(arr[top_i])
    runner = float(arr[idx[1]])
    gap = top_p - runner
    if top_p >= 0.58 and gap >= 0.18:
        tier = "high"
    elif top_p >= 0.45 or gap >= 0.12:
        tier = "medium"
    else:
        tier = "low"
    tier_note_en = {
        "high": "The strongest class is clearly ahead of the others.",
        "medium": "One class leads, but alternatives still have noticeable weight.",
        "low": "Probabilities are close; treat the verdict as tentative.",
    }
    tier_note_ru = {
        "high": "Наиболее вероятный класс заметно впереди остальных.",
        "medium": "Есть лидирующий класс, но альтернативы всё ещё заметны.",
        "low": "Распределение близко; воспринимайте вердикт как предварительный.",
    }
    return {
        "tier": tier,
        "tier_note_en": tier_note_en[tier],
        "tier_note_ru": tier_note_ru[tier],
        "top_label": LABELS_ORDERED[top_i],
        "top_probability": round(top_p, 4),
        "margin_over_runner_up": round(gap, 4),
        "distribution": {
            LABELS_ORDERED[j]: round(float(arr[j]), 4) for j in range(len(LABELS_ORDERED))
        },
    }


def _build_user_facing(report: dict, claim_preview: str) -> dict:
    ensemble = report.get("ensemble_mean_of_available_models")
    neural = report.get("neural")
    classical = report.get("classical")
    walton = report.get("walton_cqg_bundle") if isinstance(report.get("walton_cqg_bundle"), dict) else {}

    verdict_label: str | None = None
    verdict_source_en = ""

    if isinstance(ensemble, dict) and ensemble.get("label"):
        verdict_label = str(ensemble["label"])
        verdict_source_en = (
            "Taken as the headline result because we average calibrated probabilities from "
            "every verifier that ran successfully (classical TF–IDF and neural RuBERT)."
        )
        verdict_source_ru = (
            "Итог показан как основной: он получен усреднением вероятностей всех успешно "
            "отработавших верификаторов (классическая TF‑IDF модель и нейросетевая RuBERT)."
        )
        conf_probs = ensemble.get("proba")
        confidence = (
            _confidence_breakdown(conf_probs) if isinstance(conf_probs, list) and len(conf_probs) == 3 else {}
        )
    elif _label_if_ok(neural):
        verdict_label = str(neural["label"])
        verdict_source_en = (
            "Only the neural verifier produced a verdict; headline follows that output."
        )
        verdict_source_ru = (
            "Сработала только нейросетевая модель — итог взят из её ответа."
        )
        pr = neural.get("proba")
        confidence = _confidence_breakdown(pr) if isinstance(pr, list) and len(pr) == 3 else {}
    elif _label_if_ok(classical, "label"):
        verdict_label = str(classical["label"])
        verdict_source_en = (
            "Only the classical pipeline produced a verdict; headline follows that output."
        )
        verdict_source_ru = (
            "Сработала только классическая модель — итог взят из её ответа."
        )
        pr = classical.get("proba")
        confidence = _confidence_breakdown(pr) if isinstance(pr, list) and len(pr) == 3 else {}
    elif walton.get("aggregate_label_hypothesis_from_nli"):
        verdict_label = str(walton["aggregate_label_hypothesis_from_nli"])
        verdict_source_en = (
            "Headline follows the NLI-based aggregate over retrieved snippets "
            "(no classical/neural ensemble was available)."
        )
        verdict_source_ru = (
            "Итог взят из агрегата NLI по найденным фрагментам (классификаторы недоступны)."
        )
        confidence = {}
    else:
        verdict_label = "Not Enough Evidence"
        verdict_source_en = "No model returned a usable verdict."
        verdict_source_ru = "Ни одна модель не вернула используемый вердикт."
        confidence = {}

    assert verdict_label is not None
    headline_en = VERDICT_HEADLINE_EN.get(verdict_label, verdict_label)
    headline_ru = VERDICT_HEADLINE_RU.get(verdict_label, verdict_label)
    summary_en = VERDICT_SUMMARY_EN.get(verdict_label, "")
    summary_ru = VERDICT_SUMMARY_RU.get(verdict_label, "")

    rows = []
    cl = _label_if_ok(classical)
    if cl:
        rows.append(
            {
                "component_en": "Classical (TF–IDF + linear model)",
                "component_ru": "Классическая модель (TF–IDF + линейный классификатор)",
                "verdict": cl,
            }
        )
    nn = _label_if_ok(neural)
    if nn:
        rows.append(
            {
                "component_en": "Neural (RuBERT fine-tuned on claim–evidence pairs)",
                "component_ru": "Нейросеть (дообученный RuBERT по парам «утверждение — доказательство»)",
                "verdict": nn,
            }
        )
    nli_agg = walton.get("aggregate_label_hypothesis_from_nli")
    if nli_agg and "error" not in walton:
        rows.append(
            {
                "component_en": "NLI over retrieved corpus snippets (entailment-style)",
                "component_ru": "NLI по фрагментам из корпуса (стиль «следует / не следует»)",
                "verdict": str(nli_agg),
            }
        )

    labels_only = [r["verdict"] for r in rows]
    if not rows:
        agreement_en = "No sub-model returned a usable three-way label (check errors in the technical block below)."
        agreement_ru = (
            "Ни один подкомпонент не вернул используемый трёхклассовый ярлык (см. ошибки в техническом блоке ниже)."
        )
    elif len(set(labels_only)) == 1:
        agreement_en = "All available sub-models point to the same three-way label."
        agreement_ru = "Все доступные подмодели дают один и тот же трёхклассовый ярлык."
    else:
        agreement_en = (
            "Sub-models disagree. The headline still uses the averaged classical+neural score when both exist; "
            "otherwise the first available strong signal. Read each row below and treat low confidence as “unclear”."
        )
        agreement_ru = (
            "Подмодели расходятся. Заголовок по-прежнему опирается на усреднение классики и нейросети, "
            "если обе отработали; иначе — на первый доступный сигнал. Смотрите строки ниже; при низкой уверенности "
            "считайте вывод неоднозначным."
        )

    reasons_en = [
        verdict_source_en,
        summary_en,
        agreement_en,
        (
            "Evidence for this run is mainly the post text itself (first ~4000 characters) plus, when available, "
            "similar lines retrieved from your gold CSV via BM25."
        ),
        (
            "NLI scores describe textual entailment (entail / contradict / neutral), then map to Supported / Refuted "
            "/ Not Enough Evidence; they complement but do not duplicate the verifier models."
        ),
    ]
    reasons_ru = [
        verdict_source_ru,
        summary_ru,
        agreement_ru,
        (
            "В качестве доказательного контекста в основном используется текст самого поста (до ~4000 символов) "
            "и при наличии — похожие строки из вашего gold CSV через BM25."
        ),
        (
            "Оценки NLI описывают текстовое следование (следует / противоречит / нейтрально), затем переводятся в "
            "Supported / Refuted / Not Enough Evidence; они дополняют, но не дублируют верификаторы."
        ),
    ]

    caveats_en = (
        "This is an experimental assistant for research—not legal or journalistic fact-checking. "
        "Automated mistakes are possible; use source links and human review for any important decision."
    )
    caveats_ru = (
        "Это исследовательский инструмент, а не юридическая или редакционная проверка фактов. "
        "Ошибки автоматики возможны; для важных решений опирайтесь на первоисточники и экспертизу человека."
    )

    quick_read_en = (
        f"{headline_en}. {VERDICT_SUMMARY_EN.get(verdict_label, '')} "
        f"Confidence: {(confidence.get('tier') + '.') if confidence else 'unknown.'}"
    )
    quick_read_ru = (
        f"{headline_ru}. {VERDICT_SUMMARY_RU.get(verdict_label, '')} "
        f"Уверенность: {('уровень ' + confidence['tier']) if confidence else 'не определена'}."
    )

    return {
        "read_this_first": {"one_line_en": quick_read_en.strip(), "one_line_ru": quick_read_ru.strip()},
        "headline_final_verdict": {
            "label": verdict_label,
            "short_title_en": headline_en,
            "short_title_ru": headline_ru,
            "what_it_means_en": summary_en,
            "what_it_means_ru": summary_ru,
            "why_headline_was_chosen_en": verdict_source_en,
            "why_headline_was_chosen_ru": verdict_source_ru,
            "confidence": confidence,
        },
        "how_models_voted": rows,
        "agreement_explained_en": agreement_en,
        "agreement_explained_ru": agreement_ru,
        "why_these_numbers": {"bullet_points_en": reasons_en, "bullet_points_ru": reasons_ru},
        "important_limitations_en": caveats_en,
        "important_limitations_ru": caveats_ru,
        "claim_we_analysed_preview": claim_preview[:500],
    }


def analyze_post_text(post_text: str, art: Path, save_dir: Path) -> dict:
    save_dir.mkdir(parents=True, exist_ok=True)
    claim = pick_claim_sentence(post_text)
    evidence = post_text[:4000]

    ce_line = combine_claim_evidence(
        pd.DataFrame([{"normalized_claim": claim, "evidence_text": evidence}])
    )["_ce"].values[0]

    report: dict = {"normalized_claim_estimate": claim}
    probs_stack: list[np.ndarray] = []

    try:
        pipe, meta = load_classical_model(art)
        pred_id = pipe.predict(np.array([ce_line]))[0]
        probs = pipe.predict_proba(np.array([ce_line]))[0].astype(float)
        report["classical"] = {"label_id": int(pred_id), "label": LABELS_ORDERED[int(pred_id)], "proba": probs.tolist()}
        probs_stack.append(probs)
        bar_probabilities_png(probs, LABELS_ORDERED, claim[:220], save_dir / "classical_probs.png")
    except Exception as exc:
        report["classical"] = {"error": str(exc)}

    try:
        nn_lab, nv = neural_predict_one(claim, evidence, art)
        v = np.asarray(nv, dtype=float)
        report["neural"] = {"label": nn_lab, "proba": v.tolist()}
        probs_stack.append(v)
        bar_probabilities_png(v, LABELS_ORDERED, claim[:220], save_dir / "neural_probs.png")
    except Exception as exc:
        report["neural"] = {"error": str(exc)}

    corpus_path = default_evidence_corpus_csv()

    walton_bundle = {}

    try:
        nli = RussianNLI()
        same_doc_probs = nli.predict_proba(evidence, claim)
        walton_bundle["same_document_nli"] = same_doc_probs
        probs_rows = []

        corpus_path_eff = corpus_path if (corpus_path and corpus_path.exists()) else None
        if corpus_path_eff:
            retriever = build_retriever_from_gold_csv(Path(corpus_path_eff))
            query = build_retrieval_query(claim, post_text[:1200])
            hits = retriever.search(query, top_k=6)
            for hit in hits:
                snippet = hit.get("snippet") or ""
                probs_rows.append(nli.predict_proba(snippet, claim))
            agg = aggregate_ranked_nli(probs_rows) if probs_rows else aggregate_ranked_nli([same_doc_probs])
            walton_bundle["retrieval_hits_considered"] = len(probs_rows)
            walton_bundle["aggregate_nli_probs"] = agg["probs"]
            walton_bundle["aggregate_label_hypothesis_from_nli"] = agg["label"]
        keys = ["entailment", "contradiction", "neutral"]
        vals = [float(same_doc_probs[k]) for k in keys]
        bar_probabilities_png(vals, keys, "NLI same-document", save_dir / "nli_same_doc.png")
    except Exception as exc:
        walton_bundle["error"] = str(exc)

    report["walton_cqg_bundle"] = walton_bundle

    if probs_stack:
        fused = _mean_probs(probs_stack)
        fused_label = LABELS_ORDERED[int(np.argmax(fused))]
        report["ensemble_mean_of_available_models"] = {
            "label": fused_label,
            "proba": fused.tolist(),
        }
        bar_probabilities_png(fused, LABELS_ORDERED, "Ensemble averaged", save_dir / "ensemble_mean.png")

    user_facing = _build_user_facing(report, claim)
    final_report: dict = {"user_facing": user_facing}
    final_report.update(report)

    (save_dir / "full_report.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return final_report
