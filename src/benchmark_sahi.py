import argparse
import csv
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction

from benchmark_models import ROOT, IMAGES, RESULTS, prepare_ground_truth


def evaluate(ground_truth, predictions, image_ids):
    if predictions:
        detections = ground_truth.loadRes(predictions)
    else:
        detections = COCO()
        detections.dataset = {
            "images": ground_truth.dataset["images"],
            "categories": ground_truth.dataset["categories"],
            "annotations": [],
        }
        detections.createIndex()

    evaluator = COCOeval(ground_truth, detections, "bbox")
    evaluator.params.imgIds = image_ids

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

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
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(total_gt, 1),
        "AP50": evaluator.stats[1],
        "AP50-95": evaluator.stats[0],
        "AP_small": evaluator.stats[3],
        "AP_medium": evaluator.stats[4],
        "AP_large": evaluator.stats[5],
    }


def predict(image, model, mode, args):
    if mode == "standard":
        return get_prediction(
            image,
            model,
            verbose=0,
        )

    return get_sliced_prediction(
        image,
        model,
        slice_height=args.slice_size,
        slice_width=args.slice_size,
        overlap_height_ratio=args.overlap,
        overlap_width_ratio=args.overlap,
        perform_standard_pred=True,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        verbose=0,
    )


def load_image(name):
    with Image.open(IMAGES / name) as image:
        return np.array(image.convert("RGB"))


def benchmark(model, mode, ground_truth, frames, args):
    print(f"\nBenchmark : {mode}")

    predictions = []
    processing_times = []

    # Echauffement du GPU
    sample = load_image(frames[len(frames) // 2][0])

    for _ in range(3):
        predict(sample, model, mode, args)

    torch.cuda.synchronize(0)

    for i, (name, image_id) in enumerate(frames, start=1):
        image = load_image(name)

        torch.cuda.synchronize(0)
        start = perf_counter()

        result = predict(image, model, mode, args)

        torch.cuda.synchronize(0)
        elapsed = (perf_counter() - start) * 1000

        processing_times.append(elapsed)

        for prediction in result.object_prediction_list:
            if prediction.category.name != "car":
                continue

            x1, y1, x2, y2 = prediction.bbox.to_xyxy()

            predictions.append({
                "image_id": image_id,
                "category_id": 1,
                "bbox": [
                    float(x1),
                    float(y1),
                    float(x2 - x1),
                    float(y2 - y1),
                ],
                "score": float(prediction.score.value),
            })

        if i % 20 == 0 or i == len(frames):
            print(
                f"{i}/{len(frames)} images - "
                f"{mean(processing_times):.2f} ms/image",
                flush=True,
            )

    metrics = evaluate(
        ground_truth,
        predictions,
        [image_id for _, image_id in frames],
    )

    return {
        "model": args.model,
        "mode": mode,
        "images": len(frames),
        "imgsz": args.imgsz,
        "slice_size": args.slice_size if mode == "sahi" else 0,
        "overlap": args.overlap if mode == "sahi" else 0,
        **metrics,
        "processing_ms": mean(processing_times),
        "FPS": 1000 / mean(processing_times),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", default="yolo26s_visdrone.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--slice-size", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="benchmark_sahi.csv")

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit doit etre positif ou nul")

    if args.slice_size <= 0 or args.imgsz <= 0:
        parser.error("Les dimensions doivent etre positives")

    if not 0 <= args.overlap < 1:
        parser.error("--overlap doit etre compris entre 0 et 1 exclu")

    if not torch.cuda.is_available():
        raise RuntimeError("GPU non disponible")

    ground_truth, image_ids = prepare_ground_truth()
    frames = sorted(image_ids.items())

    if not frames:
        raise RuntimeError("Aucune image de validation")

    # Selection repartie dans le dataset
    if 0 < args.limit < len(frames):
        indices = np.linspace(
            0, len(frames) - 1, args.limit, dtype=int
        )
        frames = [frames[i] for i in indices]

    print("Nombre d'images :", len(frames))

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(ROOT / args.model),
        confidence_threshold=0.001,
        image_size=args.imgsz,
        device="cuda:0",
    )

    scores = []

    for mode in ("standard", "sahi"):
        result = benchmark(
            model,
            mode,
            ground_truth,
            frames,
            args,
        )

        scores.append(result)

        with (RESULTS / args.output).open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=scores[0].keys(),
            )
            writer.writeheader()
            writer.writerows(scores)

        print(result)

    print("\nBenchmark termine")
