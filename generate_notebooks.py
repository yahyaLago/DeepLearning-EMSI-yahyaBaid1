"""Génère les 3 notebooks du projet Deep Learning EMSI (alignés sur src/)."""
import json
from pathlib import Path

ROOT = Path(__file__).parent


def nb(cells):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": text.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


def save(name, cells):
    path = ROOT / name
    path.write_text(json.dumps(nb(cells), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Créé : {path}")


HEADER = """## Livrables EMSI (§9)

| # | Élément | Emplacement |
|---|---------|-------------|
| 1 | Rapport PDF | `rapport/rapport_scientifique.md` |
| 2 | Code commenté | `src/` |
| 3 | Notebook / script | ce fichier + `main.py` |
| 4 | Annexe | `annexe/` (via `py main.py`) |"""


partie1 = [
    md(HEADER),
    md("""# Partie I — MLP sur données tabulaires

**Dataset :** Breast Cancer Wisconsin (`sklearn`)  
**Tâche :** classification binaire maligne / bénigne

Ce notebook illustre : `nn.Module` vs `Sequential`, initialisations, `state_dict`, device CPU/GPU et métriques."""),
    md("## 1. Configuration et chargement des données"),
    code("""import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from src.partie1_mlp import (
    RNG_SEED,
    HIDDEN_LAYERS,
    BreastCancerMLP,
    create_sequential_mlp,
    prepare_breast_cancer_data,
    build_dataloaders,
    resolve_device,
    set_global_seed,
    WEIGHT_INIT_SCHEMES,
    fit_mlp,
    infer_labels,
)

set_global_seed()
device = resolve_device()
split = prepare_breast_cancer_data()
train_loader, val_loader = build_dataloaders(split)

n_inputs = split.x_train.shape[1]
n_outputs = len(split.y_train)
print("Couches cachées :", HIDDEN_LAYERS)
print("Train / val / test :", len(split.x_train), len(split.x_val), len(split.x_test))"""),
    md("## 2. Architecture personnalisée (`BreastCancerMLP`)"),
    code("""model_custom = BreastCancerMLP(n_inputs, n_outputs).to(device)
print(model_custom)
for name, param in model_custom.named_parameters():
    print(f"  {name:35s} {tuple(param.shape)}")"""),
    md("## 3. Variante `Sequential`"),
    code("""model_seq = create_sequential_mlp(n_inputs, n_outputs).to(device)
print(model_seq)"""),
    md("## 4. Comparaison des initialisations"),
    code("""init_scores = {}
for scheme in WEIGHT_INIT_SCHEMES:
    _, _, val_acc = fit_mlp(
        BreastCancerMLP(n_inputs, n_outputs),
        train_loader, val_loader, device,
        init_key=scheme, epochs=40,
    )
    init_scores[scheme] = val_acc
    print(f"{scheme:18s} → val acc = {val_acc:.4f}")"""),
    md("## 5. Sauvegarde du checkpoint"),
    code("""import torch
from src.experiment_io import CHECKPOINTS

best_model, _, _ = fit_mlp(
    BreastCancerMLP(n_inputs, n_outputs),
    train_loader, val_loader, device,
    init_key="xavier_uniform", epochs=45,
)
ckpt = CHECKPOINTS / "breast_cancer_mlp_state.pth"
torch.save({"state_dict": best_model.state_dict()}, ckpt)
print("Checkpoint :", ckpt)"""),
    md("## 6. Évaluation test — Sequential vs Custom"),
    code("""from sklearn.metrics import classification_report

seq_model, _, _ = fit_mlp(
    create_sequential_mlp(n_inputs, n_outputs),
    train_loader, val_loader, device,
    init_key="xavier_uniform", epochs=45,
)

for label, net in [("Sequential", seq_model), ("Custom", best_model)]:
    preds = infer_labels(net, split.x_test, device)
    print(f"\\n=== {label} ===")
    print(classification_report(split.y_test, preds, target_names=split.class_names))"""),
    md("""## 7. Question de synthèse

**Dans quelle mesure un MLP bien paramétré convient-il à la classification tabulaire ?**

Développer dans le rapport : rôle de la normalisation, impact des initialisations, limites (pas de structure spatiale/temporelle)."""),
    md("## 8. Export annexe"),
    code("""from src import partie1_mlp
partie1_mlp.run(export=True, epochs=45)
print("→ annexe/partie1/")"""),
]

partie2 = [
    md(HEADER),
    md("""# Partie II — CNN sur CIFAR-10

**Dataset :** CIFAR-10 (`torchvision`)  
**Tâche :** classification 10 classes, images 32×32 RGB

Contenu : convolution manuelle, LeNet adapté, expériences architecturales, feature maps, comparaison MLP aplati."""),
    md("## 1. Vérification conv / pooling manuels"),
    code("""import numpy as np
import torch
import torch.nn.functional as F
from src.partie2_cnn import manual_cross_correlation, manual_max_pooling

X = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
K = np.array([[0, 1], [2, 3]], dtype=np.float32)
manual = manual_cross_correlation(X, K)
torch_out = F.conv2d(torch.tensor(X).view(1,1,4,4), torch.tensor(K).view(1,1,2,2)).squeeze().numpy()
print("Manuel :\\n", manual)
print("PyTorch :\\n", torch_out)
print("Écart max :", np.abs(manual - torch_out).max())
print("MaxPool manuel :\\n", manual_max_pooling(X))"""),
    md("## 2. Modèles `CifarLeNet` et `FlatPixelClassifier`"),
    code("""from src.partie2_cnn import CifarLeNet, FlatPixelClassifier

print(CifarLeNet())
print("\\n--- Baseline MLP ---\\n")
print(FlatPixelClassifier())"""),
    md("## 3. Entraînement comparatif"),
    code("""import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader, Subset
from src.partie2_cnn import train_image_model, RNG_SEED, TRAIN_SUBSET

torch.manual_seed(RNG_SEED)
device = __import__("torch").device("cuda" if __import__("torch").cuda.is_available() else "cpu")

tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
train_full = torchvision.datasets.CIFAR10(root="data_cifar", train=True, download=True, transform=tfm)
test_set = torchvision.datasets.CIFAR10(root="data_cifar", train=False, download=True, transform=tfm)
idx = torch.randperm(len(train_full))[:TRAIN_SUBSET].tolist()
train_loader = DataLoader(Subset(train_full, idx), batch_size=96, shuffle=True)
test_loader = DataLoader(test_set, batch_size=200)

cnn, hist_cnn = train_image_model(CifarLeNet(), train_loader, test_loader, device, epochs=10, tag="CNN")
mlp, hist_mlp = train_image_model(FlatPixelClassifier(), train_loader, test_loader, device, epochs=10, tag="MLP")"""),
    md("## 4. Visualisation des courbes"),
    code("""import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(hist_cnn["loss"], label="CNN"); ax[0].plot(hist_mlp["loss"], label="MLP")
ax[0].set_title("Perte"); ax[0].legend()
ax[1].plot(hist_cnn["acc"], label="CNN"); ax[1].plot(hist_mlp["acc"], label="MLP")
ax[1].set_title("Accuracy test"); ax[1].legend()
plt.show()"""),
    md("## 5. Question de synthèse + export"),
    code("""from src import partie2_cnn
partie2_cnn.run(export=True, epochs=10)
print("→ annexe/partie2/")"""),
]

partie3 = [
    md(HEADER),
    md("""# Partie III — RNN, LSTM, GRU et Seq2Seq

**Dataset :** corpus parallèle EN→FR (ManyThings / fra-eng)  
**Tâches :** modèle de langage, traduction Seq2Seq, décodage glouton/beam, BLEU"""),
    md("## 1. Chargement du corpus"),
    code("""from src.corpus import load_parallel_pairs

train_pairs, val_pairs = load_parallel_pairs(max_train=9000, max_val=900)
print(len(train_pairs), "paires train |", len(val_pairs), "val")
print("Exemple :", train_pairs[0])"""),
    md("## 2. Architecture Seq2Seq"),
    code("""from src.partie3_seq2seq import (
    LanguageModelCell,
    SourceEncoder,
    TargetDecoder,
    EncoderDecoderTranslator,
    EMBED_SIZE,
    HIDDEN_SIZE,
)
print(f"Embed={EMBED_SIZE}, Hidden={HIDDEN_SIZE}")
print(EncoderDecoderTranslator(SourceEncoder(1000, 0), TargetDecoder(1000, 0)))"""),
    md("## 3. Exécution complète + export"),
    code("""from src import partie3_seq2seq
metrics = partie3_seq2seq.run(export=True, lm_epochs=3, s2s_epochs=5)
print(metrics)
print("→ annexe/partie3/")"""),
    md("""## 4. Question de synthèse

Justifier le passage RNN → LSTM/GRU → encodeur–décodeur en s'appuyant sur les perplexités, la courbe Seq2Seq et les scores BLEU exportés dans l'annexe."""),
]

save("partie1_MLP_tabulaire.ipynb", partie1)
save("partie2_CNN_images.ipynb", partie2)
save("partie3_RNN_Seq2Seq.ipynb", partie3)
