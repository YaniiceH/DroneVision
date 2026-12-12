# DroneVision

Projet industriel ESILV - DaVinciHive

Le but du projet est de détecter des voitures à partir de vidéos prises par un drone. 

## Installation

Cloner le projet :

```bash
git clone https://github.com/YaniiceH/DroneVision.git
cd DroneVision
```

Créer un environnement Python :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Installer les dépendances :

```bash
pip install ultralytics pillow numpy pycocotools
```

## Dataset

Télécharger les datasets VisDrone2019-VID-train et VisDrone2019-VID-val et les placer dans le dossier datasets.

Le dataset contient :

- 24 201 images pour l'entraînement
- 2 846 images pour la validation

On utilise uniquement la classe voiture.

## Scripts

- `inspect_dataset.py` : vérifie les images et les annotations.
- `analyze_dataset.py` : analyse la taille des voitures et leur occultation.
- `prepare_dataset.py` : convertit les annotations au format YOLO.
- `train_model.py` : permet d'entraîner les modèles.
- `benchmark_models.py` : compare les performances des modèles.

## Utilisation

Analyser et préparer le dataset :

```bash
python src/inspect_dataset.py
python src/analyze_dataset.py
python src/prepare_dataset.py
```

Entraîner un modèle :

```bash
python src/train_model.py --model yolo11n.pt --epochs 30 --batch 32 --imgsz 640
```

Comparer deux modèles :

```bash
python src/benchmark_models.py --models yolo11n.pt yolo11n_visdrone.pt --output benchmark_finetuning.csv
```

Les scripts d'entraînement et de benchmark sont actuellement configurés pour utiliser un GPU. Les poids entraînés doivent être disponibles localement.

## Résultats

### Avant et après entraînement

| Modèle | AP50-95 avant | AP50-95 après |
|---|---:|---:|
| YOLO11n | 20,37 % | 31,92 % |
| YOLO26n | 21,04 % | 33,50 % |
| YOLO26s | 28,28 % | 37,96 % |

### Résultats après entraînement

| Modèle | Précision | Recall | AP petits objets |
|---|---:|---:|---:|
| YOLO11n | 78,03 % | 44,62 % | 15,06 % |
| YOLO26n | 75,06 % | 53,07 % | 13,30 % |
| YOLO26s | 71,41 % | 59,49 % | 17,60 % |

La précision et le recall sont mesurés avec une confiance de 0,25 et un IoU de 0,50.

### Tests de résolution sur YOLO26s

| Résolution | AP50-95 | Temps d'inférence |
|---|---:|---:|
| 640 px | 38,1 % | 1,2 ms |
| 960 px | 40,4 % | 1,6 ms |
| 1280 px | 41,7 % | 2,6 ms |

Tests réalisés sur RTX 4090 avec le même modèle entraîné à 640 px, avec un batch de 8.

Les résultats concernent le jeu de validation. 

## Expériences

Les résultats et les paramètres des différentes expériences sont disponibles dans le dossier `experiments`.

Pour la suite, on va tester SAHI, travailler sur la détection des petites voitures et mesurer les performances sur Raspberry Pi.

