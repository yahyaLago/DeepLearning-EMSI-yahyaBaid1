# Livrables du projet — Deep Learning EMSI

Conformément au **§9 du sujet PDF**, chaque étudiant(e) remet **4 éléments**. Ce dépôt les organise ainsi :

| # | Livrable demandé | Emplacement dans ce projet |
|---|------------------|----------------------------|
| **1** | Rapport scientifique structuré (introduction, objectifs, méthodologie, implémentation, résultats, interprétation, limites, conclusion) | `rapport/rapport_scientifique.md` → à exporter en **PDF** pour le dépôt |
| **2** | Code source complet et bien commenté | Dossier `src/` (`partie1_mlp.py`, `partie2_cnn.py`, `partie3_seq2seq.py`, `experiment_io.py`, `corpus.py`, `vocab_utils.py`) |
| **3** | Notebook **ou** script principal exécutable | **Notebooks** : `partie1_MLP_tabulaire.ipynb`, `partie2_CNN_images.ipynb`, `partie3_RNN_Seq2Seq.ipynb` — **Script** : `main.py` |
| **4** | Annexe expérimentale (courbes, tableaux, métriques, visualisations) | Dossier `annexe/` (généré après exécution) |

## Générer l'annexe et les métriques

```powershell
cd c:\Users\YOGA\Desktop\CNN
py -m pip install -r requirements.txt
py main.py
```

Fichiers produits automatiquement :

- `annexe/partie1/figures/` — courbes d'initialisation, matrices de confusion
- `annexe/partie2/figures/` — MLP vs CNN, feature maps
- `annexe/partie3/figures/` — perplexité RNN/LSTM/GRU, perte Seq2Seq
- `annexe/partie*/tableaux/` — CSV et `metrics.json`
- `rapport/resultats_experimentaux.json` — chiffres à recopier dans le rapport

## Rédaction du rapport

1. Exécuter `py main.py` (ou les 3 notebooks cellule par cellule).
2. Ouvrir `rapport/rapport_scientifique.md`.
3. Remplacer les blocs `[[...]]` par vos résultats (valeurs dans `resultats_experimentaux.json`).
4. Insérer les figures de `annexe/` dans le PDF final.
5. Personnaliser l'analyse (travail **individuel** obligatoire).

## Archive à remettre (suggestion)

```
Nom_Prenom_DeepLearning/
├── rapport_scientifique.pdf
├── LIVRABLES.md
├── main.py
├── requirements.txt
├── partie1_MLP_tabulaire.ipynb
├── partie2_CNN_images.ipynb
├── partie3_RNN_Seq2Seq.ipynb
├── src/
├── annexe/
└── checkpoints/
```
