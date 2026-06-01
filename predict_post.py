import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.env_paths import artifact_dir
from src.predict_engine import analyze_post_text

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Analyze one social post CSV row or plaintext.")
    ap.add_argument("--post-file")
    ap.add_argument("--post-text", default="")
    ap.add_argument("--out-dir")
    ns = ap.parse_args()
    text = ""
    if ns.post_file:
        text = Path(ns.post_file).read_text(encoding="utf-8")
    else:
        text = ns.post_text or sys.stdin.read()
    out_base = artifact_dir()
    sd = Path(ns.out_dir) if ns.out_dir else out_base / "last_inference"
    result = analyze_post_text(text.strip(), out_base, sd)
    print(json.dumps(result, indent=2, ensure_ascii=False))
