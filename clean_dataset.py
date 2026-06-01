import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.dataset_clean import clean_gold_csv
from src.env_paths import default_gold_csv

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=str(default_gold_csv()))
    ap.add_argument('--output', default=r'D:\MEGA\MEGA Share\NSU\vkr\MyWork\manual_russian_gold_verified_cleaned.csv')
    a = ap.parse_args()
    rep = clean_gold_csv(a.input, a.output)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
