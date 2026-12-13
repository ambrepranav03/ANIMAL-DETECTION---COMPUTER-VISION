"""Evaluate weights on a dataset split and print precision / recall / mAP.

    python training/evaluate.py --split test
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import CUSTOM_WEIGHTS  # noqa: E402
from models.trainer import evaluate_model  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(CUSTOM_WEIGHTS))
    ap.add_argument("--data", default=str(HERE / "dataset.yaml"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if not Path(a.weights).exists():
        sys.exit(f"Weights not found: {a.weights}. Train first (training/train.py).")
    metrics, out = evaluate_model(a.weights, a.data, a.split, a.imgsz, a.device, True, str(HERE / "runs"), f"eval_{a.split}")
    print(json.dumps(metrics, indent=2))
    print("Plots saved to", out)


if __name__ == "__main__":
    main()
