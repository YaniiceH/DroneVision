# DroneVision

Projet industriel ESILV - DaVinciHive

Le but du projet est de détecter des voitures à partir de vidéos prises par un drone et d'optimiser les modèles pour une utilisation sur systèmes embarqués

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
pip install -r requirements.txt
```

Une version de PyTorch compatible avec le GPU utilisé est nécessaire.

## Dataset

On utilise VisDrone2019-VID-train et VisDrone2019-VID-val.

- 24 201 images d'entraînement
- 2 846 images de validation
- 537 122 annotations de voitures

On utilise uniquement la classe voiture.

## Scripts

- `download_dataset.py` : téléchargement du dataset.
- `inspect_dataset.py` : vérification du dataset.
- `analyze_dataset.py` : analyse de la taille et de l'occlusion des voitures.
- `prepare_dataset.py` : conversion des annotations au format YOLO.
- `train_model.py` : entraînement des modèles.
- `benchmark_models.py` : comparaison des modèles.
- `benchmark_sahi.py` : comparaison avec et sans SAHI.
- `benchmark_resolution.py` : comparaison des résolutions.

## Utilisation

Télécharger et préparer le dataset :

```bash
python src/download_dataset.py
python src/inspect_dataset.py
python src/analyze_dataset.py
python src/prepare_dataset.py
```

Entraîner un modèle :

```bash
python src/train_model.py --model yolo11n.pt --epochs 30 --batch 32 --imgsz 640
```

Comparer les modèles :

```bash
python src/benchmark_models.py --models yolo11n.pt yolo11n_visdrone.pt
```

Tester SAHI :

```bash
python src/benchmark_sahi.py --model yolo26s_visdrone.pt
```

Comparer les résolutions :

```bash
python src/benchmark_resolution.py
```

Les benchmarks utilisent actuellement le GPU. Les poids entraînés doivent être disponibles à la racine du projet.

## Résultats

### Fine-tuning sur VisDrone

| Modèle | AP50-95 avant | AP50-95 après |
|---|---:|---:|
| YOLO11n | 20,37 % | 31,92 % |
| YOLO26n | 21,04 % | 33,50 % |
| YOLO26s | 28,28 % | 37,96 % |

### SAHI

Test avec YOLO26s, des découpes de 640x640 px et un chevauchement de 20 %.

| Métrique | Sans SAHI | Avec SAHI |
|---|---:|---:|
| Précision | 71,93 % | 50,33 % |
| Recall | 59,25 % | 74,50 % |
| AP small | 17,41 % | 17,40 % |
| Temps de traitement | 32 ms | 367 ms |

SAHI permet de détecter plus de voitures mais n'améliore quasiment pas l'AP small dans cette configuration.

### Comparaison des résolutions

Résultats en AP small :

| Modèle | 640 px | 960 px | 1280 px |
|---|---:|---:|---:|
| YOLO11n | 14,83 % | 15,78 % | 15,74 % |
| YOLO26n | 13,07 % | 17,82 % | 18,71 % |
| YOLO26s | 17,41 % | 22,34 % | 20,50 % |

Pour l'instant, YOLO26s à 960 px donne les meilleurs résultats sur les petits objets.

Tous les résultats concernent le jeu de validation. 

## Expériences

Les résultats des benchmarks, les courbes d'entraînement et les paramètres utilisés sont disponibles dans le dossier `experiments`.

## Suite du projet

- Tester d'autres architectures comme D-FINE.
- Améliorer la détection des petites voitures.
- Ajouter le tracking sur les vidéos.
- Optimiser les modèles pour Raspberry Pi.
- Évaluer les modèles sur le jeu de test.
