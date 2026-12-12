from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "VisDrone2019-VID-val"

sequences = DATASET / "sequences"
annotations = DATASET / "annotations"

for sequence in sorted(sequences.iterdir()):
    if sequence.is_dir():
        frames = list(sequence.glob("*.jpg"))
        annotation_file = annotations / f"{sequence.name}.txt"

        print(f"Sequence : {sequence.name}")
        print(f"Nombre de frames : {len(frames)}")
        print(f"Annotations disponibles : {annotation_file.exists()}")
        print("-" * 50)
