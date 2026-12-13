"""Fine-tune YOLO11 on the prepared animal dataset.

    python training/train.py                          (defaults: yolo11s, 50 epochs)
    python training/train.py --epochs 100 --model yolo11m.pt --batch 8 --device 0

On success it writes models/weights/best.pt, models/weights/training_results.json and
the training graphs in models/weights/training_artifacts/ (shown in the app's Model Information page).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import CUSTOM_WEIGHTS  # noqa: E402
from models.trainer import train_model  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "dataset.yaml"))
    ap.add_argument("--model", default="yolo11s.pt", help="pretrained base: yolo11n/s/m/l/x.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="lower this if you run out of memory")
    ap.add_argument("--device", default=None, help="'cpu', '0' for first GPU, or leave empty for auto")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="animal_yolo11")
    ap.add_argument("--export-to", type=Path, default=CUSTOM_WEIGHTS)
    a = ap.parse_args()
    if not Path(a.data).exists():
        sys.exit(f"{a.data} not found. Run training/prepare_dataset.py first.")
    info = train_model(a.data, a.model, a.epochs, a.imgsz, a.batch, a.device, a.patience, a.workers,
                       project=HERE / "runs", name=a.name, export_to=a.export_to)
    print(json.dumps(info["metrics"], indent=2))
    print(f"\nTrained weights: {info['weights']}\nRestart the app (or Settings > Reload model) to use them.")


if __name__ == "__main__":
    main()
