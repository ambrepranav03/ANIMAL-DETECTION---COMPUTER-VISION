"""Fine-tune / evaluate YOLO11 and export artefacts for the app."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from config.settings import CUSTOM_WEIGHTS, TRAINING_ARTIFACTS_DIR, TRAINING_RESULTS_JSON


def _metrics(m) -> dict:
    return {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50),
            "mAP50-95": float(m.box.map)}


def evaluate_model(weights: str | Path, data: str | Path, split: str = "test", imgsz: int = 640,
                   device: str | None = None, plots: bool = True, project: str | None = None, name: str = "eval"):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    m = model.val(data=str(data), split=split, imgsz=imgsz, device=device, plots=plots, project=project,
                  name=name, exist_ok=True, verbose=False)
    return _metrics(m), Path(m.save_dir)


def train_model(data: str | Path, base_model: str = "yolo11s.pt", epochs: int = 50, imgsz: int = 640,
                batch: int = 16, device: str | None = None, patience: int = 15, workers: int = 2,
                project: str | Path = "runs", name: str = "animal_yolo11",
                export_to: Path = CUSTOM_WEIGHTS, artifacts_dir: Path = TRAINING_ARTIFACTS_DIR,
                results_json: Path = TRAINING_RESULTS_JSON) -> dict:
    """Fine-tune a pretrained YOLO11 on *data*, evaluate on the test split, export best.pt + metrics."""
    from ultralytics import YOLO
    model = YOLO(base_model)
    model.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device, patience=patience,
                workers=workers, project=str(Path(project).resolve()), name=name, exist_ok=True, plots=True)
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"Training finished but {best} was not produced.")
    export_to.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, export_to)

    metrics, eval_dir = evaluate_model(best, data, "test", imgsz, device, True, str(run_dir.parent), name + "_test")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for src_dir in (run_dir, eval_dir):
        for fname in ("results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png",
                      "PR_curve.png", "F1_curve.png"):
            f = src_dir / fname
            if f.exists() and not (fname.startswith("confusion") and src_dir == run_dir and (eval_dir / fname).exists()):
                shutil.copy2(f, artifacts_dir / fname)
    info = {"base_model": base_model, "epochs": epochs, "imgsz": imgsz, "data": str(data), "eval_split": "test",
            "metrics": metrics, "weights": str(export_to), "run_dir": str(run_dir)}
    results_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
