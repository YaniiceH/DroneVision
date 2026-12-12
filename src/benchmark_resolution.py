import csv
from argparse import Namespace

import torch
from sahi import AutoDetectionModel

from benchmark_sahi import (
    ROOT,
    RESULTS,
    prepare_ground_truth,
    benchmark,
)

MODELS = [
    "yolo11n_visdrone.pt",
    "yolo26n_visdrone.pt",
    "yolo26s_visdrone.pt",
]

RESOLUTIONS = [640, 960, 1280]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU non disponible")

    ground_truth, image_ids = prepare_ground_truth()
    frames = sorted(image_ids.items())

    scores = []
    output = RESULTS / "benchmark_resolution.csv"

    for weights in MODELS:
        for size in RESOLUTIONS:
            print("\n" + "=" * 60)
            print(f"Modele : {weights}")
            print(f"Resolution : {size}")
            print("=" * 60)

            args = Namespace(
                model=weights,
                imgsz=size,
                slice_size=640,
                overlap=0.2,
            )

            model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(ROOT / weights),
                confidence_threshold=0.001,
                image_size=size,
                device="cuda:0",
            )

            result = benchmark(
                model,
                "standard",
                ground_truth,
                frames,
                args,
            )

            scores.append(result)

            with output.open("w", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=scores[0].keys(),
                )
                writer.writeheader()
                writer.writerows(scores)

            print(result)

            del model
            torch.cuda.empty_cache()

    print("\nBenchmark termine")
    print(f"Resultats : {output}")


if __name__ == "__main__":
    main()
