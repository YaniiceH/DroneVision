from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "VisDrone2019-VID-val"

annotations = DATASET / "annotations"
sequences = DATASET / "sequences"

all_areas = []
all_occlusions = []


def show_stats(areas, occlusions):
    total = len(areas)

    if total == 0:
        return

    small = sum(a < 32**2 for a in areas)
    medium = sum(32**2 <= a <= 96**2 for a in areas)
    large = sum(a > 96**2 for a in areas)

    print(f"Surface mediane : {median(areas):.2f} px2")
    print(f"Petits objets : {small / total * 100:.2f}%")
    print(f"Objets moyens : {medium / total * 100:.2f}%")
    print(f"Grands objets : {large / total * 100:.2f}%")

    print(f"Sans occultation : {occlusions.count(0) / total * 100:.2f}%")
    print(f"Occultation partielle : {occlusions.count(1) / total * 100:.2f}%")
    print(f"Occultation forte : {occlusions.count(2) / total * 100:.2f}%")


for file in sorted(annotations.glob("*.txt")):

    widths = []
    heights = []
    areas = []
    occlusions = []

    for line in file.read_text().splitlines():

        values = line.split(",")

        if len(values) != 10:
            continue

        width = int(values[4])
        height = int(values[5])
        score = int(values[6])
        category = int(values[7])
        occlusion = int(values[9])

        if category == 4 and score == 1 and width > 0 and height > 0:
            widths.append(width)
            heights.append(height)
            areas.append(width * height)
            occlusions.append(occlusion)

    frame_count = len(
        list((sequences / file.stem).glob("*.jpg"))
    )

    print(f"Sequence : {file.stem}")
    print(f"Annotations voitures : {len(areas)}")

    if areas:
        print(f"Largeur moyenne : {mean(widths):.2f} px")
        print(f"Hauteur moyenne : {mean(heights):.2f} px")
        show_stats(areas, occlusions)

    if frame_count:
        print(f"Voitures/frame : {len(areas) / frame_count:.2f}")

    all_areas.extend(areas)
    all_occlusions.extend(occlusions)

    print("-" * 50)

print("STATISTIQUES GLOBALES")
print(f"Total annotations : {len(all_areas)}")
show_stats(all_areas, all_occlusions)