import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.env_paths import artifact_dir, default_gold_csv
from src.nn_train import train_neural_model

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(default_gold_csv()))
    args = ap.parse_args()
    train_neural_model(pd.read_csv(args.csv), artifact_dir())
