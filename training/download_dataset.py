"""Download animal images + boxes from Open Images V7 (via FiftyOne) in YOLO format.

    python training/download_dataset.py --per-class 300

Needs:  pip install fiftyone      (large package; only needed for this step)
Output: training/datasets/animals/{images,labels}/{train,val,test}
Open Images: images CC BY 2.0, annotations CC BY 4.0 (https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.classes import WANTED_CLASSES  # noqa: E402

OUT = Path(__file__).resolve().parent / "datasets" / "animals"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300, help="approx. training images per class")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
        from fiftyone.utils.openimages import get_classes
    except ImportError:
        sys.exit("FiftyOne is not installed. Run:  pip install fiftyone   then retry.")

    available = set(get_classes())
    classes = [c for c in WANTED_CLASSES if c in available]
    missing = [c for c in WANTED_CLASSES if c not in available]
    print(f"Using {len(classes)} classes. Not available in Open Images V7: {missing or 'none'}")
    if not classes:
        sys.exit("None of the wanted classes exist in Open Images.")
    splits = {"train": ("train", args.per_class * len(classes)),
              "val": ("validation", max(50, args.per_class // 5) * len(classes)),
              "test": ("test", max(50, args.per_class // 5) * len(classes))}
    args.out.mkdir(parents=True, exist_ok=True)
    for yolo_split, (oi_split, n) in splits.items():
        print(f"\n== {oi_split}: up to {n} images ==")
        ds = foz.load_zoo_dataset("open-images-v7", split=oi_split, label_types=["detections"],
                                  classes=classes, max_samples=n, only_matching=True,
                                  dataset_name=f"animals-{yolo_split}", drop_existing_dataset=True)
        ds.export(export_dir=str(args.out), dataset_type=fo.types.YOLOv5Dataset, label_field="ground_truth",
                  split=yolo_split, classes=classes)
    print(f"\nDone. Dataset in {args.out}\nNext: python training/prepare_dataset.py")


if __name__ == "__main__":
    main()
