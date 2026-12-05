# DroneVision

## Projet

Le but du projet est de détecter des voitures à partir de vidéos prises par drone. On cherche ensuite à améliorer la détection et à réduire le temps de calcul pour pouvoir faire tourner le modèle sur un système embarqué.

On travaille principalement avec Python, YOLO, PyTorch et OpenCV.

## Installation

Cloner le repo :

    git clone https://github.com/YaniiceH/DroneVision.git
    cd DroneVision

Créer un environnement virtuel :

    python -m venv .venv

Activer l'environnement sous Windows :

    .\.venv\Scripts\Activate.ps1

Sous Linux :

    source .venv/bin/activate

Installer les dépendances nécessaires pour les scripts actuels :

    python -m pip install pillow

## Dataset

On utilise VisDrone-VID

Lien : https://github.com/VisDrone/VisDrone-Dataset

Il faut télécharger le trainset et le valset, puis les décompresser dans un dossier `datasets` à la racine du projet.

Les datasets ne sont pas sur GitHub car ils sont trop volumineux.

## Organisation du projet

    DroneVision/
    ├── datasets/
    │   ├── VisDrone2019-VID-train/
    │   └── VisDrone2019-VID-val/
    ├── src/
    │   ├── inspect_dataset.py
    │   ├── analyze_dataset.py
    │   └── prepare_dataset.py
    └── README.md

## Scripts

- `inspect_dataset.py` : vérifier le contenu du dataset.
- `analyze_dataset.py` : analyser les annotations, les tailles des voitures et les occultations.
- `prepare_dataset.py` : convertir les annotations VisDrone au format YOLO.

Pour lancer les scripts depuis la racine du projet :

    python src/inspect_dataset.py
    python src/analyze_dataset.py
    python src/prepare_dataset.py

Le dernier script génère automatiquement le dossier `visdrone_yolo` qui sera utilisé pour l'entraînement.

## Suite du projet

- Comparaison des modèles YOLO
- Fine-tuning sur VisDrone
- Détection sur vidéo
- SAHI et tracking
- Optimisation pour l'embarqué