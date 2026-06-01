"""Transformer fine-tuning for claim vs evidence triple classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def evidence_group(row) -> str:
    blob = str(row.get("evidence_text", ""))[:800] + str(row.get("source_url", ""))
    import hashlib

    return hashlib.sha1(blob.encode("utf-8", errors="ignore")).hexdigest()[:16]


def train_neural_model(df: pd.DataFrame, artifact_dir: Path) -> None:
    import json as _json
    import os

    from datasets import Dataset
    from sklearn.metrics import classification_report, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    LABELS_ORDERED = ["Supported", "Refuted", "Not Enough Evidence"]
    LABEL_TO_ID = {l: i for i, l in enumerate(LABELS_ORDERED)}

    df = df[df["label"].isin(LABELS_ORDERED)].reset_index(drop=True)
    groups = df.apply(evidence_group, axis=1).values
    y = df["label"].map(LABEL_TO_ID).astype(int).values

    splitter_iter = None
    tr_idx: np.ndarray | None = None
    va_idx: np.ndarray | None = None
    try:
        splitter_iter = list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
                np.zeros(len(df)), y, groups
            )
        )
    except ValueError:
        pass

    if splitter_iter:
        tr_idx, va_idx = splitter_iter[0]

    if tr_idx is None or va_idx is None:
        from sklearn.model_selection import train_test_split

        tr_idx, va_idx = train_test_split(
            np.arange(len(df)), test_size=0.2, random_state=42, stratify=y
        )
        tr_idx = np.asarray(tr_idx, dtype=int)
        va_idx = np.asarray(va_idx, dtype=int)

    set_seed(42)
    use_cuda = torch.cuda.is_available()

    ckpt_name = os.environ.get("WALTON_NN_BASE", "DeepPavlov/rubert-base-cased")
    out = artifact_dir / "neural_verifier"
    out.mkdir(parents=True, exist_ok=True)

    if "WALTON_SEQ_LEN" in os.environ:
        seq_len = int(os.environ["WALTON_SEQ_LEN"])
    else:
        # Match original default (320) on GPU; shorter on CPU to avoid RAM OOM.
        seq_len = 320 if use_cuda else 160

    if not use_cuda:
        try:
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        except Exception:
            pass

    tokenizer = AutoTokenizer.from_pretrained(ckpt_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        ckpt_name, num_labels=len(LABELS_ORDERED), ignore_mismatched_sizes=True
    )

    if os.environ.get("WALTON_GRAD_CKPT", "1" if not use_cuda else "0") == "1":
        model.gradient_checkpointing_enable()
        setattr(model.config, "use_cache", False)

    tr_df = df.iloc[tr_idx]
    va_df = df.iloc[va_idx]

    def pack(frame: pd.DataFrame):
        evs, clms, labs = [], [], []
        for _, row in frame.iterrows():
            evs.append(str(row["evidence_text"])[:2600])
            clms.append(str(row["normalized_claim"])[:440])
            labs.append(LABEL_TO_ID[str(row["label"])])
        return {"evidence": evs, "claim": clms, "labels": labs}

    def tok_fn(batch):
        t = tokenizer(
            batch["evidence"],
            batch["claim"],
            truncation=True,
            max_length=seq_len,
            padding=False,
        )
        t["labels"] = batch["labels"]
        return t

    ds_tr = Dataset.from_dict(pack(tr_df)).map(tok_fn, batched=True, remove_columns=["evidence", "claim"])
    ds_va = Dataset.from_dict(pack(va_df)).map(tok_fn, batched=True, remove_columns=["evidence", "claim"])
    collator = DataCollatorWithPadding(tokenizer)

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        return {
            "accuracy": float(((preds == labels).mean())),
            "macro_f1": float(f1_score(labels, preds, average="macro")),
        }

    epochs = float(os.environ.get("WALTON_NN_EPOCHS", "2"))
    lr = float(os.environ.get("WALTON_NN_LR", "2e-5"))
    if "WALTON_NN_BATCH" in os.environ:
        bs = max(1, int(os.environ["WALTON_NN_BATCH"]))
    else:
        bs = 8 if use_cuda else 1

    if "WALTON_GRAD_ACCUM" in os.environ:
        grad_accum = max(1, int(os.environ["WALTON_GRAD_ACCUM"]))
    else:
        grad_accum = 1 if use_cuda else 8

    common_args = dict(
        output_dir=str(out / "trainer_scratch"),
        learning_rate=lr,
        lr_scheduler_type="cosine",
        weight_decay=0.02,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=min(bs, 8) if use_cuda else 1,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        save_strategy="epoch",
        logging_steps=max(10, max(len(ds_tr) // max(bs * grad_accum, 1) // 8, 1)),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        fp16=bool(use_cuda),
        dataloader_num_workers=0,
        dataloader_pin_memory=bool(use_cuda),
        report_to="none",
    )
    try:
        targs = TrainingArguments(**common_args, evaluation_strategy="epoch")
    except TypeError:
        targs = TrainingArguments(**common_args, eval_strategy="epoch")

    import inspect

    trainer_kw = dict(
        model=model,
        args=targs,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        data_collator=collator,
        compute_metrics=metrics,
    )
    _sig = inspect.signature(Trainer.__init__).parameters
    if "tokenizer" in _sig:
        trainer_kw["tokenizer"] = tokenizer
    elif "processing_class" in _sig:
        trainer_kw["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kw)
    trainer.train()
    preds = trainer.predict(ds_va).predictions.argmax(axis=-1).tolist()
    y_true = df.iloc[va_idx]["label"].map(LABEL_TO_ID).astype(int).tolist()
    rep = classification_report(y_true, preds, target_names=LABELS_ORDERED, digits=4, zero_division=0)
    trainer.save_model(str(out / "model"))
    tokenizer.save_pretrained(str(out / "tokenizer"))
    (out / "report.txt").write_text(rep, encoding="utf-8")
    (out / "meta.json").write_text(
        _json.dumps({"checkpoint": ckpt_name, "seq_len": seq_len}, indent=2), encoding="utf-8"
    )


def neural_predict_one(claim: str, evidence: str, artifact_dir: Path):
    """Return label vector for one claim-evidence pair using saved weights."""
    import json
    import os

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    root = artifact_dir / "neural_verifier"
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    model = AutoModelForSequenceClassification.from_pretrained(root / "model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    if "WALTON_SEQ_LEN" in os.environ:
        sl = int(os.environ["WALTON_SEQ_LEN"])
    else:
        mp = root / "meta.json"
        if mp.is_file():
            sl = int(json.loads(mp.read_text(encoding="utf-8")).get("seq_len", 160))
        else:
            sl = 320 if device.type == "cuda" else 160
    batch = tokenizer(
        evidence[:2600],
        claim[:440],
        return_tensors="pt",
        truncation=True,
        max_length=sl,
    ).to(device)
    with torch.no_grad():
        logits = model(**batch).logits[0]
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    order = ["Supported", "Refuted", "Not Enough Evidence"]
    return order[int(probs.argmax())], probs
