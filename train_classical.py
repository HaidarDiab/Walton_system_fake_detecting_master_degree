import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.classical_baselines import train_classical_suite
from src.env_paths import artifact_dir, default_gold_csv

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(default_gold_csv()))
    a = ap.parse_args()
    rep = train_classical_suite(pd.read_csv(a.csv), artifact_dir())
    print("winner", rep["winner"])
    print(json.dumps(rep["models"][rep["winner"]]["cv_summary"], indent=2))
