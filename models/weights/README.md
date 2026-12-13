# Model weights

| File | Meaning |
|------|---------|
| `best.pt` | **Your custom-trained weights.** Created by `python training/train.py`. The app uses this file first. |
| `yolo11n.pt` | **FALLBACK baseline** (generic COCO model). Downloaded automatically on first run if `best.pt` is missing. It is NOT custom trained and only knows 10 COCO animal classes. |
| `training_results.json`, `training_artifacts/` | Metrics and graphs written by `train.py`; shown on the *Model Information* page. |

No trained weights are shipped in this ZIP (training needs a dataset download and hours of compute).
