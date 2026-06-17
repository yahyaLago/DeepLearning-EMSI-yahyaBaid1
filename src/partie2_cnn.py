"""
Partie II — CNN sur CIFAR-10 (torchvision).

Implémentation manuelle de la corrélation 2D et du max-pooling,
architecture LeNet adaptée, comparaison avec un classifieur MLP aplati.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from .experiment_io import (
    FIG_STYLE,
    append_global_summary,
    apply_plot_style,
    save_figure,
    save_metrics,
    save_table,
)

RNG_SEED = 2026
DATA_ROOT = "data_cifar"
TRAIN_SUBSET = 10_000
BATCH_TRAIN = 96
BATCH_TEST = 200


def manual_cross_correlation(
    image: np.ndarray, kernel: np.ndarray, pad: int = 0, step: int = 1
) -> np.ndarray:
    """Corrélation 2D canal unique — boucles explicites pour la pédagogie."""
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)
    if pad:
        image = np.pad(image, pad, mode="constant")

    k_h, k_w = kernel.shape
    out_h = (image.shape[0] - k_h) // step + 1
    out_w = (image.shape[1] - k_w) // step + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    for row in range(out_h):
        for col in range(out_w):
            patch = image[
                row * step : row * step + k_h,
                col * step : col * step + k_w,
            ]
            output[row, col] = float((patch * kernel).sum())
    return output


def manual_max_pooling(image: np.ndarray, window: int = 2, step: int = 2) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    out_h = (image.shape[0] - window) // step + 1
    out_w = (image.shape[1] - window) // step + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    for row in range(out_h):
        for col in range(out_w):
            patch = image[
                row * step : row * step + window,
                col * step : col * step + window,
            ]
            output[row, col] = patch.max()
    return output


class CifarLeNet(nn.Module):
    """LeNet-like pour images 32×32 — blocs features + tête linéaire."""

    def __init__(
        self,
        num_classes: int = 10,
        filters: tuple[int, int] = (8, 20),
        mix_channels: bool = False,
    ):
        super().__init__()
        f1, f2 = filters
        feature_layers: list[nn.Module] = [
            nn.Conv2d(3, f1, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(f1, f2, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        if mix_channels:
            feature_layers.extend([nn.Conv2d(f2, f2, kernel_size=1), nn.ReLU(inplace=True)])

        self.extractor = nn.Sequential(*feature_layers)
        flat_dim = f2 * 6 * 6
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extractor(x))


class FlatPixelClassifier(nn.Module):
    """Baseline : chaque pixel traité indépendamment via un MLP."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 384),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def train_image_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    tag: str = "model",
) -> tuple[nn.Module, dict[str, list[float]]]:
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(2, epochs // 2), gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    metrics = {"loss": [], "acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_n = images.size(0)
            epoch_loss += loss.item() * batch_n
            correct += (logits.argmax(1) == labels).sum().item()
            total += batch_n

        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                test_correct += (model(images).argmax(1) == labels).sum().item()
                test_total += labels.size(0)

        test_acc = test_correct / test_total
        metrics["loss"].append(epoch_loss / total)
        metrics["acc"].append(test_acc)
        scheduler.step()
        print(f"  [{tag}] époque {epoch}/{epochs} | acc_test={test_acc:.4f}")

    return model, metrics


def run(export: bool = True, epochs: int = 10) -> dict:
    torch.manual_seed(RNG_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device PyTorch : {device}")

    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=True, transform=normalize
    )
    test_set = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=False, download=True, transform=normalize
    )

    if TRAIN_SUBSET:
        indices = torch.randperm(len(train_full))[:TRAIN_SUBSET].tolist()
        train_set: torch.utils.data.Dataset = Subset(train_full, indices)
    else:
        train_set = train_full

    train_loader = DataLoader(train_set, batch_size=BATCH_TRAIN, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_TEST, shuffle=False, num_workers=0)

    demo_image = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    demo_kernel = np.array([[0, 1], [2, 3]], dtype=np.float32)
    manual_conv = manual_cross_correlation(demo_image, demo_kernel)
    torch_conv = F.conv2d(
        torch.tensor(demo_image).view(1, 1, 4, 4),
        torch.tensor(demo_kernel).view(1, 1, 2, 2),
    ).squeeze().numpy()
    conv_gap = float(np.abs(manual_conv - torch_conv).max())

    print("Entraînement du CNN LeNet adapté...")
    cnn_net, cnn_hist = train_image_model(
        CifarLeNet(), train_loader, test_loader, device, epochs=epochs, tag="CNN-LeNet"
    )

    print("Entraînement du classifieur MLP aplati...")
    mlp_net, mlp_hist = train_image_model(
        FlatPixelClassifier(), train_loader, test_loader, device, epochs=epochs, tag="MLP-aplati"
    )

    arch_trials = {}
    trial_configs = {
        "config_reference": {},
        "filtres_elargis": {"filters": (16, 32)},
        "pointwise_mix": {"mix_channels": True},
    }
    quick_epochs = max(4, epochs // 2)

    for name, kwargs in trial_configs.items():
        _, trial_hist = train_image_model(
            CifarLeNet(**kwargs),
            train_loader,
            test_loader,
            device,
            epochs=quick_epochs,
            tag=name,
        )
        arch_trials[name] = trial_hist["acc"][-1]

    results = {
        "device": str(device),
        "seed": RNG_SEED,
        "train_subset": TRAIN_SUBSET,
        "ecart_max_conv_manuel_pytorch": conv_gap,
        "test_acc_cnn": cnn_hist["acc"][-1],
        "test_acc_mlp": mlp_hist["acc"][-1],
        "experiences_architecturales": arch_trials,
    }

    if export:
        apply_plot_style()
        colors = FIG_STYLE["palette"]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

        axes[0].plot(cnn_hist["loss"], color=colors[0], linewidth=2, label="CNN LeNet")
        axes[0].plot(mlp_hist["loss"], color=colors[1], linewidth=2, linestyle="--", label="MLP aplati")
        axes[0].set_title("Perte moyenne (entraînement)")
        axes[0].set_xlabel("Époque")
        axes[0].legend()

        axes[1].plot(cnn_hist["acc"], color=colors[0], linewidth=2, marker="s", markevery=2, label="CNN LeNet")
        axes[1].plot(mlp_hist["acc"], color=colors[1], linewidth=2, marker="o", markevery=2, label="MLP aplati")
        axes[1].set_title("Précision sur le jeu de test")
        axes[1].set_xlabel("Époque")
        axes[1].legend()

        save_figure(fig, "partie2", "courbe_mlp_vs_cnn.png")
        save_table("partie2", arch_trials, "experiences_architecturales.csv")

        cnn_net.eval()
        sample_batch, _ = next(iter(test_loader))
        sample_batch = sample_batch.to(device)
        with torch.no_grad():
            activation_maps = cnn_net.extractor(sample_batch[:1])

        maps = activation_maps[0].cpu()
        n_maps = min(8, maps.shape[0])
        fig, axes = plt.subplots(2, 4, figsize=(11, 4.5))
        axes_flat = axes.flatten()
        for i in range(n_maps):
            axes_flat[i].imshow(maps[i].numpy(), cmap="plasma")
            axes_flat[i].set_title(f"Canal {i + 1}")
            axes_flat[i].axis("off")
        for j in range(n_maps, len(axes_flat)):
            axes_flat[j].axis("off")
        fig.suptitle("Cartes d'activation — première couche convolutive")
        save_figure(fig, "partie2", "feature_maps.png")

        save_metrics("partie2", results)
        append_global_summary({"partie": "II_CNN", **results})

    return results
