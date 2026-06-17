"""
Partie I — Classification tabulaire avec un MLP PyTorch.

Jeu : Breast Cancer Wisconsin (sklearn).
Points couverts : Module vs Sequential, initialisations, GPU, state_dict, métriques.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .experiment_io import (
    CHECKPOINTS,
    FIG_STYLE,
    append_global_summary,
    apply_plot_style,
    save_figure,
    save_metrics,
    save_table,
)

RNG_SEED = 2026
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
HIDDEN_LAYERS = (96, 48, 24)


@dataclass
class SplitData:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    scaler: StandardScaler


def resolve_device() -> torch.device:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device PyTorch : {dev}")
    return dev


def set_global_seed(seed: int = RNG_SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def prepare_breast_cancer_data(seed: int = RNG_SEED) -> SplitData:
    """Charge, normalise et partitionne le dataset (75 % / 10 % / 15 %)."""
    raw = load_breast_cancer()
    features = raw.data.astype(np.float32)
    labels = raw.target.astype(np.int64)

    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features, labels, test_size=0.25, random_state=seed, stratify=labels
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout, y_holdout, test_size=0.60, random_state=seed, stratify=y_holdout
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)

    return SplitData(
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=list(raw.feature_names),
        class_names=list(raw.target_names),
        scaler=scaler,
    )


def build_dataloaders(split: SplitData, batch_size: int = BATCH_SIZE):
    train_loader = DataLoader(
        TensorDataset(torch.tensor(split.x_train), torch.tensor(split.y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(split.x_val), torch.tensor(split.y_val)),
        batch_size=batch_size,
    )
    return train_loader, val_loader


class BreastCancerMLP(nn.Module):
    """Réseau feed-forward avec normalisation par batch entre les couches cachées."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 2,
        hidden: tuple[int, ...] = HIDDEN_LAYERS,
        dropout: float = 0.15,
    ):
        super().__init__()
        h1, h2, h3 = hidden
        self.block = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, h3),
            nn.ReLU(),
            nn.Linear(h3, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def create_sequential_mlp(input_dim: int, output_dim: int) -> nn.Sequential:
    """Version fonctionnelle équivalente en capacité (sans BatchNorm)."""
    h1, h2, h3 = HIDDEN_LAYERS
    return nn.Sequential(
        nn.Linear(input_dim, h1),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(h1, h2),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(h2, h3),
        nn.ReLU(),
        nn.Linear(h3, output_dim),
    )


def _init_gaussian(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.zeros_(module.bias)


def _init_unit_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, 1.0)
        nn.init.zeros_(module.bias)


def _init_xavier(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


WEIGHT_INIT_SCHEMES = {
    "normale": _init_gaussian,
    "poids_unitaires": _init_unit_weights,
    "xavier_uniform": _init_xavier,
}


def epoch_loop(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    running_loss, hits, count = 0.0, 0, 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        batch_n = batch_x.size(0)
        running_loss += loss.item() * batch_n
        hits += (logits.argmax(dim=1) == batch_y).sum().item()
        count += batch_n

    return running_loss / count, hits / count


def fit_mlp(
    template: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    init_key: str = "xavier_uniform",
    epochs: int = 50,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    model = copy.deepcopy(template).to(device)
    model.apply(WEIGHT_INIT_SCHEMES[init_key])

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_weights, best_val_acc = None, 0.0

    for _ in range(epochs):
        train_loss, _ = epoch_loop(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = epoch_loop(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model, history, best_val_acc


def infer_labels(model: nn.Module, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor_x = torch.tensor(features, dtype=torch.float32, device=device)
        return model(tensor_x).argmax(dim=1).cpu().numpy()


def export_confusion_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str,
    filename: str,
) -> None:
    apply_plot_style()
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=FIG_STYLE["figsize_square"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_ylabel("Classe réelle")
    ax.set_xlabel("Classe prédite")
    save_figure(fig, "partie1", filename)


def run(export: bool = True, epochs: int = 50) -> dict:
    set_global_seed()
    device = resolve_device()
    split = prepare_breast_cancer_data()
    train_loader, val_loader = build_dataloaders(split)

    n_inputs = split.x_train.shape[1]
    n_outputs = len(np.unique(split.y_train))

    init_scores: dict[str, float] = {}
    init_histories: dict[str, dict] = {}

    for scheme in WEIGHT_INIT_SCHEMES:
        _, history, val_acc = fit_mlp(
            BreastCancerMLP(n_inputs, n_outputs),
            train_loader,
            val_loader,
            device,
            init_key=scheme,
            epochs=epochs,
        )
        init_scores[scheme] = val_acc
        init_histories[scheme] = history
        print(f"  Init {scheme:16s} → val acc = {val_acc:.4f}")

    if export:
        apply_plot_style()
        fig, ax = plt.subplots(figsize=FIG_STYLE["figsize_wide"])
        colors = FIG_STYLE["palette"]
        for idx, (scheme, hist) in enumerate(init_histories.items()):
            ax.plot(
                hist["val_acc"],
                label=scheme.replace("_", " "),
                color=colors[idx % len(colors)],
                linewidth=2,
                marker="o",
                markevery=max(1, epochs // 8),
                markersize=4,
            )
        ax.set_xlabel("Numéro d'époque")
        ax.set_ylabel("Précision (validation)")
        ax.set_title("Partie I — Sensibilité à l'initialisation des poids")
        ax.legend(loc="lower right")
        save_figure(fig, "partie1", "courbe_initialisations.png")
        save_table("partie1", init_scores, "comparaison_initialisations.csv")

    custom_model, _, _ = fit_mlp(
        BreastCancerMLP(n_inputs, n_outputs),
        train_loader,
        val_loader,
        device,
        init_key="xavier_uniform",
        epochs=epochs,
    )

    checkpoint_path = CHECKPOINTS / "breast_cancer_mlp_state.pth"
    torch.save(
        {
            "architecture": "BreastCancerMLP",
            "state_dict": custom_model.state_dict(),
            "scaler_mean": split.scaler.mean_,
            "scaler_scale": split.scaler.scale_,
            "n_features": n_inputs,
            "n_classes": n_outputs,
            "hidden_layers": HIDDEN_LAYERS,
        },
        checkpoint_path,
    )

    sequential_model, _, _ = fit_mlp(
        create_sequential_mlp(n_inputs, n_outputs),
        train_loader,
        val_loader,
        device,
        init_key="xavier_uniform",
        epochs=epochs,
    )

    test_metrics = {}
    for label, model in [("Sequential", sequential_model), ("Custom", custom_model)]:
        predictions = infer_labels(model, split.x_test, device)
        test_metrics[label] = {
            "accuracy": float(accuracy_score(split.y_test, predictions)),
            "precision": float(precision_score(split.y_test, predictions, average="weighted")),
            "recall": float(recall_score(split.y_test, predictions, average="weighted")),
            "f1": float(f1_score(split.y_test, predictions, average="weighted")),
        }

        if export:
            export_confusion_figure(
                split.y_test,
                predictions,
                split.class_names,
                f"Matrice de confusion — modèle {label}",
                f"confusion_matrix_{label.lower()}.png",
            )
            report = classification_report(
                split.y_test, predictions, target_names=split.class_names
            )
            report_dir = Path(__file__).parent.parent / "annexe" / "partie1" / "tableaux"
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / f"classification_report_{label.lower()}.txt").write_text(
                report, encoding="utf-8"
            )

    summary = {
        "device": str(device),
        "seed": RNG_SEED,
        "n_train": len(split.x_train),
        "n_val": len(split.x_val),
        "n_test": len(split.x_test),
        "hidden_layers": list(HIDDEN_LAYERS),
        "initialisations_val_acc": init_scores,
        "test_metrics": test_metrics,
        "checkpoint": str(checkpoint_path),
    }

    if export:
        save_metrics("partie1", summary)
        append_global_summary({"partie": "I_MLP", **summary})

    return summary
