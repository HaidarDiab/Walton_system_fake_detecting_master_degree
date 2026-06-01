"""Filesystem layout for local VS Code / Windows."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def artifact_dir(create: bool = True) -> Path:
    p = Path(os.getenv("WALTON_ARTIFACTS", repo_root() / "artifacts"))
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def default_gold_csv() -> Path:
    if os.getenv("WALTON_GOLD_CSV"):
        return Path(os.getenv("WALTON_GOLD_CSV"))
    cleaned = Path(r"D:\MEGA\MEGA Share\NSU\vkr\MyWork\manual_russian_gold_verified_cleaned.csv")
    if cleaned.exists():
        return cleaned
    return Path(r"D:\MEGA\MEGA Share\NSU\vkr\MyWork\V6\manual_russian_gold_verified.csv")


def default_evidence_corpus_csv() -> Path | None:
    if os.getenv("WALTON_EVIDENCE_CSV"):
        return Path(os.getenv("WALTON_EVIDENCE_CSV"))
    p = default_gold_csv()
    return p if p.exists() else None


def cuda_device_pref() -> str:
    return "cpu" if os.getenv("WALTON_FORCE_CPU") == "1" else "cuda"
