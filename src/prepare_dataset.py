from pathlib import Path
from collections import defaultdict
from PIL import Image
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
OUTPUT = DATASETS / "visdrone_yolo"


def convert_dataset(split):
    dataset = DATASETS / f"VisDrone2019-VID-{split}"

    images_dir = OUTPUT / "images" / split
    labels_dir = OUTPUT / "labels" / split

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    total_cars = 0

    for sequence in sorted((dataset / "sequences").iterdir()):

        if not sequence.is_dir():
            continue

        annotation_file = (
            dataset / "annotations" / f"{sequence.name}.txt"
        )

        annotations = defaultdict(list)

        for line in annotation_file.read_text().splitlines():
            if not line.strip():
                continue

            values = list(map(int, line.split(",")))

            frame_id = values[0]
            x, y, w, h = values[2:6]
            score = values[6]
            category = values[7]

            if category == 4 and score == 1 and w > 0 and h > 0:
                annotations[frame_id].append((x, y, w, h))

        for frame in sorted(sequence.glob("*.jpg")):
            frame_id = int(frame.stem)

            with Image.open(frame) as image:
                img_w, img_h = image.size

            name = f"{sequence.name}_{frame.stem}"
            labels = []

            for x, y, w, h in annotations[frame_id]:

                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(img_w, x + w)
                y2 = min(img_h, y + h)

                if x2 <= x1 or y2 <= y1:
                    continue

                cx = (x1 + x2) / 2 / img_w
                cy = (y1 + y2) / 2 / img_h
                bw = (x2 - x1) / img_w
                bh = (y2 - y1) / img_h

                labels.append(
                    f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                )

            destination = images_dir / f"{name}.jpg"

            if not destination.exists():
                try:
                    os.link(frame, destination)
                except OSError:
                    shutil.copy2(frame, destination)

            (labels_dir / f"{name}.txt").write_text(
                "\n".join(labels)
            )

            total_frames += 1
            total_cars += len(labels)

        print(f"{split} - {sequence.name} : OK")

    print(f"\nTotal frames : {total_frames}")
    print(f"Total annotations : {total_cars}\n")


convert_dataset("train")
convert_dataset("val")

yaml_content = f"""path: {OUTPUT.as_posix()}
train: images/train
val: images/val

names:
  0: car
"""

(OUTPUT / "dataset.yaml").write_text(yaml_content)

print("Conversion terminee")