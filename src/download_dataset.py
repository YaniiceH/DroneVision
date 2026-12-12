from pathlib import Path
from zipfile import ZipFile, is_zipfile

import gdown

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"

FILES = {
    "train": "1NSNapZQHar22OYzQYuXCugA3QlMndzvw",
    "val": "1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B",
}

EXPECTED_FRAMES = {
    "train": 24201,
    "val": 2846,
}


def is_complete(folder, split):
    sequences = folder / "sequences"
    annotations = folder / "annotations"

    if not sequences.is_dir() or not annotations.is_dir():
        return False

    frames = list(sequences.glob("*/*.jpg"))

    return (
        len(frames) == EXPECTED_FRAMES[split]
        and all(
            (annotations / f"{sequence.name}.txt").is_file()
            for sequence in sequences.iterdir()
            if sequence.is_dir()
        )
    )


def download_dataset(split, file_id):
    name = f"VisDrone2019-VID-{split}"
    folder = DATASETS / name
    archive = DATASETS / f"{name}.zip"

    if is_complete(folder, split):
        print(f"{name} deja disponible")
        return

    if folder.exists():
        raise RuntimeError(f"Dataset incomplet : {folder}")

    if not archive.exists():
        print(f"Telechargement de {name}")

        gdown.download(
            id=file_id,
            output=str(archive),
            quiet=False,
        )

    if not is_zipfile(archive):
        raise RuntimeError(f"Archive invalide : {archive}")

    print(f"Extraction de {name}")

    with ZipFile(archive) as zip_file:
        zip_file.extractall(DATASETS)

    if not is_complete(folder, split):
        raise RuntimeError(f"Dataset incomplet : {folder}")

    print(f"{name} disponible")


if __name__ == "__main__":
    DATASETS.mkdir(exist_ok=True)

    for split, file_id in FILES.items():
        download_dataset(split, file_id)

    print("Dataset disponible")
