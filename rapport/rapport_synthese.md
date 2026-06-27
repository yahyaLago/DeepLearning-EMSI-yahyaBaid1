# Rapport synthèse — MLP / CNN / RNN

Ce document résume en détails les jeux de données, les étapes de préparation, trois architectures MLP proposées, l'entraînement et l'évaluation pour les parties du dépôt : MLP (classification tabulaire), CNN (CIFAR-10) et Seq2Seq (EN→FR).

**Résumé**
- **Partie I (MLP)** : jeu Breast Cancer Wisconsin (sklearn). Script principal : `src/partie1_mlp.py`.
- **Partie II (CNN)** : CIFAR-10 via `torchvision`. Script principal : `src/partie2_cnn.py`.
- **Partie III (RNN / Seq2Seq)** : ManyThings fra-eng, modèles RNN/LSTM/GRU et seq2seq. Script principal : `src/partie3_seq2seq.py`.

**1. Description des datasets**
- Breast Cancer (sklearn.load_breast_cancer)
  - Type : tableau (30 features numériques), classes binaires (malin / bénin).
  - Partition utilisée : 75% entraînement / 10% validation / 15% test (voir `prepare_breast_cancer_data`).

- CIFAR-10
  - Type : images couleur 32×32, 10 classes, ensembles train/test fournis par `torchvision.datasets.CIFAR10`.
  - Le dépôt utilise un sous-ensemble d'entraînement (paramètre `TRAIN_SUBSET`) pour accélérer les essais.

- Fra-Eng (ManyThings)
  - Paires de phrases parallèles EN→FR, utilisées pour construire vocabulaires sources/cibles.
  - Séquences tronquées à `MAX_SEQ_LEN` tokens.

**2. Visualisations recommandées & snippets**
- Distribution des classes (Breast Cancer) :

```python
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
sns.countplot(x=data.target)
plt.xlabel('Classe')
plt.show()
```

- Matrice de corrélation des features (Breast Cancer) :

```python
import pandas as pd
df = pd.DataFrame(data.data, columns=data.feature_names)
sns.heatmap(df.corr(), cmap='coolwarm', vmin=-1, vmax=1)
plt.show()
```

- Courbes perte / précision (scripts existants exportent ces figures) — voir `src/partie1_mlp.py`, `src/partie2_cnn.py`, `src/partie3_seq2seq.py`.

**3. Nettoyage / préparation des données**
- Breast Cancer
  - Normalisation via `StandardScaler()` (fit sur train, transform val/test). Implémenté dans `prepare_breast_cancer_data`.
  - Stratification lors de la découpe pour conserver l'équilibre des classes.

- CIFAR-10
  - Transformations : `transforms.ToTensor()` + normalisation avec moyennes/écarts standards utilisés dans `partie2_cnn.py`.
  - Option : sous-échantillonnage d'entraînement (`TRAIN_SUBSET`).

- Fra-Eng
  - Tokenisation basique anglaise (`basic_english_tokenizer`) puis construction de vocabulaires avec seuil `min_freq=3`.
  - Padding via `pad_sequence` et tokens spéciaux `<pad>, <bos>, <eos>, <unk>`.

Code de préparation réutilisable (extraites des scripts) :

```python
# Breast Cancer
from src.partie1_mlp import prepare_breast_cancer_data
split = prepare_breast_cancer_data()

# CIFAR-10: créé via torchvision.datasets.CIFAR10

# Fra-Eng: voir src/corpus.py et src/vocab_utils.py pour loader/build_vocab
```

**4. Architectures MLP (trois variantes proposées)**
Toutes conçues pour classification (logits → CrossEntropyLoss).

- MLP-Small
  - Layers: Input → 64 → 32 → Output
  - Activations: ReLU
  - Dropout: 0.1

- MLP-Medium (équivalente au dépôt)
  - Layers: Input → 96 → 48 → 24 → Output
  - BatchNorm entre couches cachées
  - Dropout: 0.15

- MLP-Large
  - Layers: Input → 256 → 128 → 64 → Output
  - BatchNorm + Dropout 0.2

Exemple de construction (PyTorch) :

```python
import torch.nn as nn

def make_mlp(input_dim, output_dim, sizes=(96,48,24), dropout=0.15, use_bn=True):
    layers = []
    in_dim = input_dim
    for h in sizes:
        layers.append(nn.Linear(in_dim, h))
        if use_bn:
            layers.append(nn.BatchNorm1d(h))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        in_dim = h
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)
```

NB : `src/partie1_mlp.py` expose `BreastCancerMLP` et `create_sequential_mlp` déjà implementés.

**5. Entraînement (hyperparamètres et recommandations)**
- Optimiseur (dépot) : AdamW (LR=5e-4) pour tabulaire ; SGD (LR=0.01, momentum=0.9) pour images.
- Batch sizes : `BATCH_SIZE=64` pour MLP, `BATCH_TRAIN=96` pour CIFAR (défini dans script).
- Époques recommandées : 50 pour MLP, 10–20 pour CNN (dépend du subset), 5–10 pour Seq2Seq expérimental.
- Sauvegarde : `torch.save` du `state_dict` (ex. checkpoint `checkpoints/breast_cancer_mlp_state.pth`).

Commandes d'exécution rapides (depuis la racine du workspace) :

```bash
python -c "from src.partie1_mlp import run; run(export=True, epochs=50)"
python -c "from src.partie2_cnn import run; run(export=True, epochs=10)"
python -c "from src.partie3_seq2seq import run; run(export=True, lm_epochs=3, s2s_epochs=5)"
```

Assurez-vous d'avoir les dépendances (torch, torchvision, sklearn, seaborn, matplotlib, sacrebleu optionnel).

**6. Évaluation et métriques**
- Classification tabulaire : accuracy, precision, recall, F1 (moyenne pondérée). Matrices de confusion exportées (`partie1` annexe).
- CNN : précision top-1 sur le jeu de test, courbe perte vs époque.
- Seq2Seq : perplexité (sur la LM) et BLEU (sacrebleu si installé), plus courbe de perte seq2seq.

Exemples d'export disponibles dans les scripts :
- Figures : sauvegardées via `save_figure` dans `annexe/partieX/figures`.
- Tables / métriques : `save_table`, `save_metrics`.

**7. Synthèse & recommandations**
- Pour données tabulaires modérément dimensionnées (Breast Cancer) : MLP-Medium (batchnorm + dropout) offre bon compromis robustesse/complexité.
- Pour images naturelles (CIFAR-10) : CNN standard (convolutions + pooling) surpasse MLP aplati ; utiliser data augmentation complète pour meilleures performances.
- Pour traduction Seq2Seq pédagogique : GRU/LSTM donnent généralement meilleure perplexité que RNN simple ; beam search améliore BLEU sur décodage.
- Surveillance : conserver un jeu de validation stable et checkpoint du meilleur modèle (critère : val acc / val loss selon tâche).

**8. Fichiers clés**
- `src/partie1_mlp.py` — MLP, préparation, entraînement, export.
- `src/partie2_cnn.py` — CNN LeNet-like, entraînement image, visualisations.
- `src/partie3_seq2seq.py` — corpus, LM comparatif, seq2seq, décodage et BLEU.

---
Fichier généré automatiquement par l'assistant pour clore la demande. Voulez-vous que je :
- exécute les scripts et collecte les figures/métriques (nécessite GPU/temps), ou
- prépare un notebook interactif qui exécute pas-à-pas chaque partie ?

Fait : rapport sauvegardé ici : [rapport/rapport_synthese.md](rapport/rapport_synthese.md)
