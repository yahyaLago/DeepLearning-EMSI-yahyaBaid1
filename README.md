
MLP / CNN /RNN
dataset description
data visualisation
data cleaning / preparation
mlp architectures - 3 mlp
training models
evaluation
syntheses









# Deep Learning EMSI — Projet MLP, CNN et Seq2Seq

**Auteur :** Yahya Baid  
**Établissement :** EMSI Casablanca  
**Module :** Deep Learning — Année universitaire 2025–2026  
**Repository :** [DeepLearning-EMSI-yahyaBaid1](https://github.com/yahyaLago/DeepLearning-EMSI-yahyaBaid1)

## Idée générale du projet

Ce projet expérimental compare trois familles de réseaux de neurones profonds sur des données réelles aux structures distinctes :

| Partie | Architecture | Tâche | Données |
|--------|--------------|-------|---------|
| **I** | MLP (Perceptron multicouche) | Classification tabulaire | Breast Cancer Wisconsin (`sklearn`) |
| **II** | CNN (LeNet) | Classification d'images | CIFAR-10 (`torchvision`) |
| **III** | RNN / LSTM / GRU + Seq2Seq | Modèle de langage et traduction | Corpus fra-eng (ManyThings) |

L'objectif est de montrer que le paradigme supervisé (fonction paramétrique, perte, gradient) doit être instancié différemment selon la géométrie des entrées (vecteur, image, séquence).

## Structure du repository

```
DeepLearning-EMSI-yahyaBaid1/
├── README.md                          # Ce fichier
├── LIVRABLES.md                       # Guide des 4 livrables demandés
├── requirements.txt                   # Dépendances Python
├── main.py                            # Script principal exécutable (pipeline complet)
├── generate_notebooks.py              # Génération des notebooks
│
├── partie1_MLP_tabulaire.ipynb        # Notebook Partie I
├── partie2_CNN_images.ipynb           # Notebook Partie II
├── partie3_RNN_Seq2Seq.ipynb          # Notebook Partie III
├── Partie1_MLP_PyTorch.ipynb          # Notebook complémentaire Partie I
│
├── src/                               # Code source (livrable 2)
│   ├── partie1_mlp.py                 # MLP tabulaire, initialisations
│   ├── partie2_cnn.py                 # CNN, conv manuelle, LeNet
│   ├── partie3_seq2seq.py             # RNN/LSTM/GRU, encodeur-décodeur
│   ├── experiment_io.py               # Export figures et métriques
│   ├── corpus.py                      # Chargement corpus fra-eng
│   └── vocab_utils.py                 # Tokenisation
│
├── rapport/                           # Rapport scientifique (livrable 1)
│   ├── rapport DeepLearning-EMSI-yahyaBaid.pdf
│   └── resultats_experimentaux.json
│
├── annexe/                            # Annexe expérimentale (livrable 4)
│   ├── partie1/figures/ + tableaux/
│   ├── partie2/figures/ + tableaux/
│   └── partie3/figures/ + tableaux/
│
├── checkpoints/                       # Poids sauvegardés (state_dict)
└── data/                              # Corpus fra-eng (Partie III)
```

> **Note :** le dataset CIFAR-10 (`data_cifar/`, ~340 MB) n'est pas versionné. Il est téléchargé automatiquement par `torchvision` au premier exécution de la Partie II.

## Installation et exécution

```powershell
# Cloner le repository
git clone https://github.com/yahyaLago/DeepLearning-EMSI-yahyaBaid1.git
cd DeepLearning-EMSI-yahyaBaid1

# Installer les dépendances
py -m pip install -r requirements.txt

# Exécuter le pipeline complet (3 parties + export annexe)
py main.py

# Ou exécuter une seule partie
py main.py --partie 1
py main.py --partie 2
py main.py --partie 3
```

## Livrables (conformité au sujet)

| # | Élément | Emplacement |
|---|---------|-------------|
| 1 | Rapport scientifique structuré | `rapport/rapport DeepLearning-EMSI-yahyaBaid.pdf` |
| 2 | Code source complet et commenté | `src/` |
| 3 | Notebooks + script principal | `*.ipynb` + `main.py` |
| 4 | Annexe expérimentale | `annexe/` |

Voir `LIVRABLES.md` pour le détail.

## Résultats principaux

| Partie | Métrique clé | Résultat |
|--------|--------------|----------|
| I — MLP | Accuracy test (Custom) | 98,84 % |
| II — CNN | Accuracy test CNN vs MLP | 55,43 % vs 47,24 % |
| III — Seq2Seq | BLEU (greedy) | 15,97 |

Chiffres complets dans `rapport/resultats_experimentaux.json` et `annexe/summary_global.json`.

## Technologies

Python 3, PyTorch, scikit-learn, torchvision, matplotlib, seaborn, sacrebleu.
