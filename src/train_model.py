import argparse
import os
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    Path(os.getenv("DRONEVISION_DATASET", str(ROOT / "datasets" / "visdrone_yolo")))
    / "dataset.yaml"
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    model = YOLO(str(ROOT / args.model))

    model.train(
        data=str(DATASET),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=0,
        amp=True,
        cache=False,
        patience=10,
        seed=42,
        project=str(ROOT / "runs" / "training"),
        name=f"{Path(args.model).stem}_visdrone",
    )
