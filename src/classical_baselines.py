"""Classical ML baselines with grouped cross-validation (prevents evidence leakage)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.base import clone
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .label_schema import LABEL_TO_ID, LABELS_ORDERED


def combine_claim_evidence(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_ce"] = (
        out["normalized_claim"].fillna("").astype(str)
        + " [SEP] "
        + out["evidence_text"].fillna("").astype(str)
    )
    return out


def evidence_group_key(row) -> str:
    blob = (str(row.get("evidence_text", ""))[:800] + "|" + str(row.get("source_url", "")))[:1200]
    return hashlib.sha1(blob.encode("utf-8", errors="ignore")).hexdigest()[:16]


def build_char_word_union() -> FeatureUnion:
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 6),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        max_features=120_000,
    )
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[\w\#\@]{2,}\b",
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=80_000,
    )
    return FeatureUnion(
        [
            ("chars", char_vec),
            ("words", word_vec),
        ]
    )


def make_lr_baseline() -> Pipeline:
    clf = LogisticRegression(
        max_iter=4000,
        class_weight="balanced",
        C=3.0,
        solver="saga",
        random_state=42,
    )
    return Pipeline(
        [
            ("vect", build_char_word_union()),
            ("clf", clf),
        ]
)


def make_linear_svc_calibrated() -> Pipeline:
    base = LinearSVC(class_weight="balanced", max_iter=6000, dual=False, random_state=42)
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    return Pipeline([("vect", build_char_word_union()), ("clf", cal)])


def make_sgd_log() -> Pipeline:
    sgd = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        l1_ratio=0.22,
        alpha=1e-5,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("vect", build_char_word_union()), ("clf", sgd)])


def grouped_strat_cv_metrics(
    X_text: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model: Pipeline,
    n_splits: int = 5,
) -> Tuple[dict, List[Dict[str, Any]]]:
    fold_rows = []
    oof_true = []
    oof_pred = []

    try:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42).split(
            X_text, y, groups
        )
    except ValueError:
        from sklearn.model_selection import StratifiedKFold

        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X_text, y)

    for fold, (tr, va) in enumerate(splitter):
        est = clone(model)
        est.fit(X_text[tr], y[tr])
        pred = est.predict(X_text[va])
        oof_true.append(y[va])
        oof_pred.append(pred)
        fold_rows.append(
            {
                "fold": fold,
                "accuracy": float(accuracy_score(y[va], pred)),
                "macro_f1": float(f1_score(y[va], pred, average="macro")),
            }
        )

    y_t = np.concatenate(oof_true)
    y_p = np.concatenate(oof_pred)
    summary = {
        "accuracy_mean": float(np.mean([r["accuracy"] for r in fold_rows])),
        "accuracy_std": float(np.std([r["accuracy"] for r in fold_rows])),
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_rows])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in fold_rows])),
        "full_oof_accuracy": float(accuracy_score(y_t, y_p)),
        "full_oof_macro_f1": float(f1_score(y_t, y_p, average="macro")),
    }
    return summary, fold_rows


def train_classical_suite(
    df: pd.DataFrame,
    artifact_dir: Path,
) -> Dict[str, Any]:
    """Fit best classical model on full data after CV; persist joblib + report JSON."""
    df = combine_claim_evidence(df)
    df = df[df["label"].isin(LABELS_ORDERED)].reset_index(drop=True)
    groups = df.apply(evidence_group_key, axis=1).values
    y = df["label"].map(LABEL_TO_ID).astype(int).values
    X_text = df["_ce"].values

    candidates = {
        "tfidf_lr": make_lr_baseline(),
        "tfidf_linearsvc_calibrated": make_linear_svc_calibrated(),
        "tfidf_sgd_log": make_sgd_log(),
    }

    best_name = None
    best_score = -1.0
    report: Dict[str, Any] = {"models": {}}

    for name, est in candidates.items():
        summary, folds = grouped_strat_cv_metrics(X_text, y, groups, est, n_splits=5)
        report["models"][name] = {"cv_summary": summary, "folds": folds}
        if summary["macro_f1_mean"] > best_score:
            best_score = summary["macro_f1_mean"]
            best_name = name

    assert best_name is not None
    final = candidates[best_name]
    final.fit(X_text, y)

    out_dir = artifact_dir / "classical"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out_dir / "best_model.joblib")
    joblib.dump({"model_name": best_name, "labels": LABELS_ORDERED}, out_dir / "meta.joblib")

    full_pred = final.predict(X_text)
    report["winner"] = best_name
    report["train_fit_accuracy"] = float(accuracy_score(y, full_pred))
    report["train_fit_macro_f1"] = float(f1_score(y, full_pred, average="macro"))
    report["classification_report"] = classification_report(
        y,
        full_pred,
        target_names=LABELS_ORDERED,
        digits=4,
        zero_division=0,
    )

    (out_dir / "classical_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_classical_model(artifact_dir: Path) -> Tuple[Pipeline, dict]:
    d = artifact_dir / "classical"
    model = joblib.load(d / "best_model.joblib")
    meta = joblib.load(d / "meta.joblib")
    return model, meta
