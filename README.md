# Détection de masques faciaux par Transfer Learning (YOLOv8)

Projet de détection d'objets : un modèle **YOLOv8n pré-entraîné sur COCO** est adapté (fine-tuning) à la détection du port du masque, puis comparé à un **entraînement from scratch** de la même architecture afin de mesurer l'apport du transfer learning.

## Sommaire
1. [Objectifs](#objectifs)
2. [Données](#données)
3. [Méthodologie](#méthodologie)
4. [Résultats](#résultats)
5. [Analyse](#analyse)
6. [Limites et perspectives](#limites-et-perspectives)
7. [Structure du dépôt](#structure-du-dépôt)
8. [Reproduire les résultats](#reproduire-les-résultats)

## Objectifs
- Détecter et classer des visages selon trois états : `with_mask`, `without_mask`, `mask_weared_incorrect`.
- Mettre en œuvre le transfer learning (fine-tuning d'un modèle pré-entraîné) sur un petit jeu de données.
- Quantifier le gain par rapport à un entraînement sans poids pré-entraînés.

## Données
**Face Mask Detection** (Kaggle, `andrewmvd/face-mask-detection`), annotations au format Pascal VOC (XML).

| Élément | Valeur |
|---|---|
| Images | 853 |
| Boîtes annotées | 4 072 |
| `with_mask` | 3 232 (79,4 %) |
| `without_mask` | 717 (17,6 %) |
| `mask_weared_incorrect` | 123 (3,0 %) |

Le jeu est **fortement déséquilibré** : la classe `mask_weared_incorrect` est très minoritaire.

Découpage aléatoire (seed 42) : **train 597** images (70 %), **val 170** (20 %), **test 86** (10 %). Les annotations VOC sont converties au format YOLO.

![Distribution des classes](results/figures/01_distribution_classes.png)

![Exemples annotés](results/figures/02_exemples_annotations.png)

## Méthodologie
| Paramètre | Transfer learning | From scratch |
|---|---|---|
| Architecture | YOLOv8n | YOLOv8n |
| Initialisation | Poids COCO (`yolov8n.pt`) | Aléatoire (`yolov8n.yaml`) |
| Couches gelées | 10 premières (backbone) | aucune |
| Époques max | 30 | 30 |
| Early stopping | patience = 10 | patience = 10 |
| Taille d'image / batch | 640 / 16 | 640 / 16 |
| Optimiseur | AdamW (choix automatique Ultralytics) | idem |
| Seed | 42 | 42 |

Entraînement réalisé sur Kaggle (GPU Tesla T4), Ultralytics 8.4.232, environ 3 minutes par modèle. Le modèle transfer learning s'est arrêté à l'époque 29 (meilleur modèle : époque 19) ; le modèle from scratch a effectué les 30 époques.

Métriques : précision, rappel, **mAP@0.5** et **mAP@0.5:0.95**.

## Résultats

### Jeu de test (86 images, 316 boîtes)
| Modèle | Précision | Rappel | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **Transfer learning (COCO)** | **0,886** | **0,798** | **0,855** | **0,573** |
| From scratch | 0,675 | 0,544 | 0,666 | 0,423 |
| Gain | +0,211 | +0,254 | +0,189 | +0,150 |

### Par classe (jeu de validation)
| Classe | Modèle | Précision | Rappel | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| with_mask | Transfer | 0,935 | 0,900 | 0,944 | 0,648 |
| with_mask | Scratch | 0,819 | 0,843 | 0,871 | 0,572 |
| without_mask | Transfer | 0,852 | 0,766 | 0,835 | 0,517 |
| without_mask | Scratch | 0,590 | 0,601 | 0,610 | 0,339 |
| mask_weared_incorrect | Transfer | 0,776 | 0,600 | 0,674 | 0,482 |
| mask_weared_incorrect | Scratch | 0,604 | 0,233 | 0,343 | 0,208 |

Vitesse d'inférence mesurée sur T4 : environ 8 à 9 ms par image pour le modèle transfer learning.

### Courbes d'apprentissage
![Courbes d'apprentissage](results/figures/03_courbes_apprentissage.png)

### Matrice de confusion (transfer learning, normalisée)
Convention Ultralytics : les **colonnes** correspondent à la classe réelle, les lignes à la classe prédite.

![Matrice de confusion](results/figures/04_matrice_confusion.png)

### Détections sur des images de test
![Détections](results/figures/05_detections_test.png)

## Analyse
- **Convergence** : dès la première époque, le modèle pré-entraîné atteint un mAP@0.5 de 0,39 en validation, alors que le modèle from scratch reste à 0 pendant trois époques. Le transfer learning plafonne autour de 0,80 à partir de l'époque 10 environ.
- **Performance** : sur le jeu de test, le transfer learning améliore le mAP@0.5 de 0,666 à 0,855 (+0,19) et le mAP@0.5:0.95 de 0,423 à 0,573 (+0,15), pour une même architecture et un même budget d'entraînement.
- **Classe difficile** : `mask_weared_incorrect` reste la moins bien détectée (rappel de 0,60 en validation, 53 % de détections correctes sur la matrice de confusion). Elle est souvent confondue avec `with_mask`. C'est cohérent avec son très faible effectif (123 boîtes au total, 30 en validation).
- **Faux positifs** : la matrice de confusion montre des boîtes prédites sans objet réel, surtout `with_mask`, notamment dans les scènes avec beaucoup de visages.

## Limites et perspectives
- Jeu de données petit et déséquilibré ; les métriques par classe, surtout `mask_weared_incorrect`, reposent sur peu d'exemples et sont donc **peu stables**.
- Une seule exécution (seed 42), sans intervalle de confiance. Un découpage différent pourrait modifier les chiffres.
- Le modèle from scratch progressait encore à l'époque 30 : l'écart serait plus faible avec beaucoup plus d'époques, mais il resterait coûteux en temps de calcul.
- Pistes : rééquilibrage de la classe minoritaire (suréchantillonnage, augmentation ciblée), modèles plus grands (YOLOv8s/m), dégel progressif du backbone, validation croisée, comparaison avec Faster R-CNN.

## Structure du dépôt
```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── transfer_learning_face_mask.ipynb   # notebook exécuté, avec les sorties
└── results/
    ├── metrics_test.csv
    ├── metrics_per_class_val.csv
    └── figures/
        ├── 01_distribution_classes.png
        ├── 02_exemples_annotations.png
        ├── 03_courbes_apprentissage.png
        ├── 04_matrice_confusion.png
        └── 05_detections_test.png
```

## Reproduire les résultats
Le plus simple est d'utiliser Kaggle :
1. Importer `notebooks/transfer_learning_face_mask.ipynb` (File → Import Notebook).
2. Ajouter le dataset **Face Mask Detection** (`andrewmvd/face-mask-detection`) via *+ Add Input*.
3. Activer **GPU T4** et **Internet** dans les paramètres.
4. Exécuter toutes les cellules. Le chemin du dataset est détecté automatiquement.

En local : `pip install -r requirements.txt`, puis adapter la variable `SRC` au dossier contenant `images/` et `annotations/`.

## Références
- Jocher, G. et al., *Ultralytics YOLOv8*, https://github.com/ultralytics/ultralytics
- Lin, T.-Y. et al., *Microsoft COCO: Common Objects in Context*, 2014.
- Dataset : Face Mask Detection, Kaggle (andrewmvd).
