import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "VisDrone2019-VID-val"

YOLO_DATASET = Path(
    os.environ.get("DRONEVISION_DATASET", str(ROOT / "datasets" / "visdrone_yolo"))
)

IMAGES = YOLO_DATASET / "images" / "val"
RESULTS = ROOT / "results"



RESULTS.mkdir(exist_ok=True)


def prepare_ground_truth():
    images = []
    annotations = []
    image_ids = {}

    for sequence in sorted((DATASET / "sequences").iterdir()):
        if not sequence.is_dir():
            continue

        boxes = defaultdict(list)

        annotation_file = DATASET / "annotations" / f"{sequence.name}.txt"

        for line in annotation_file.read_text().splitlines():
            if line.strip():
                values = list(map(int, line.split(",")))
                boxes[values[0]].append(values)

        for frame in sorted(sequence.glob("*.jpg")):
            image_id = len(images) + 1
            name = f"{sequence.name}_{frame.name}"

            with Image.open(frame) as img:
                width, height = img.size

            images.append(
                {"id": image_id, "file_name": name, "width": width, "height": height}
            )

            image_ids[name] = image_id

            for values in boxes[int(frame.stem)]:
                x, y, w, h = values[2:6]
                score, category = values[6:8]

                ignored = category in (0, 11) or (category == 4 and score == 0)

                if not ignored and category != 4:
                    continue

                x1, y1 = max(0, x), max(0, y)
                x2 = min(width, x + w)
                y2 = min(height, y + h)

                w, h = x2 - x1, y2 - y1

                if w <= 0 or h <= 0:
                    continue

                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [x1, y1, w, h],
                        "area": w * h,
                        "iscrowd": int(ignored),
                    }
                )

    ground_truth = COCO()
    ground_truth.dataset = {
        "info": {},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "car"}],
    }

    ground_truth.createIndex()

    return ground_truth, image_ids


def benchmark(weights, ground_truth, image_ids):
    print(f"\nBenchmark : {weights}")

    model = YOLO(weights)
    car_id = next(i for i, name in model.names.items() if name == "car")

    params = {
        "device": 0,
        "imgsz": 640,
        "batch": 1,
        "rect": False,
        "half": False,
        "conf": 0.001,
        "classes": [car_id],
        "max_det": 300,
        "verbose": False,
    }

    # Echauffement du GPU
    sample = str(next(IMAGES.glob("*.jpg")))

    for _ in range(10):
        model.predict(sample, **params)

    predictions = []
    inference_times = []
    processing_times = []

    results = model.predict(source=str(IMAGES), stream=True, **params)

    for i, result in enumerate(results, start=1):
        image_id = image_ids[Path(result.path).name]

        inference_times.append(result.speed["inference"])
        processing_times.append(sum(result.speed.values()))

        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()

        for (x1, y1, x2, y2), score in zip(boxes, scores):
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                }
            )

        if i % 200 == 0:
            print(f"{i}/{len(image_ids)} frames traitees")

    assert len(inference_times) == len(image_ids)

    detections = ground_truth.loadRes(predictions)

    evaluator = COCOeval(ground_truth, detections, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # Precision et rappel a IoU 0.5 et confiance 0.25
    tp = fp = total_gt = 0

    for item in evaluator.evalImgs:
        if item is None:
            continue

        if item["aRng"] != evaluator.params.areaRng[0]:
            continue

        valid = ~np.asarray(item["dtIgnore"][0], dtype=bool)
        selected = np.asarray(item["dtScores"]) >= 0.25
        matched = np.asarray(item["dtMatches"][0]) > 0
        gt_ignore = np.asarray(item["gtIgnore"], dtype=bool)

        tp += int((valid & selected & matched).sum())
        fp += int((valid & selected & ~matched).sum())
        total_gt += int((~gt_ignore).sum())

    return {
        "model": weights,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(total_gt, 1),
        "AP50": evaluator.stats[1],
        "AP50-95": evaluator.stats[0],
        "AP_small": evaluator.stats[3],
        "AP_medium": evaluator.stats[4],
        "AP_large": evaluator.stats[5],
        "inference_ms": mean(inference_times),
        "processing_ms": mean(processing_times),
        "FPS": 1000 / mean(processing_times),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", default="benchmark.csv")
    args = parser.parse_args()

    ground_truth, image_ids = prepare_ground_truth()
    scores = []

    for weights in args.models:
        result = benchmark(weights, ground_truth, image_ids)
        scores.append(result)

        with (RESULTS / args.output).open("w") as file:
            writer = csv.DictWriter(file, fieldnames=scores[0].keys())
            writer.writeheader()
            writer.writerows(scores)

        print(result)

    print("\nBenchmark termine")
