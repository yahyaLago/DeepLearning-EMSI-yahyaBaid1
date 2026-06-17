"""
Utilitaires d'export pour l'annexe expérimentale (livrable 4).

Centralise l'écriture des figures, CSV et JSON sous annexe/ avec un style
matplotlib cohérent pour tout le projet.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNEXE_ROOT = PROJECT_ROOT / "annexe"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
RAPPORT_DIR = PROJECT_ROOT / "rapport"

# Palette et style propres au projet (distinct des rendus par défaut)
FIG_STYLE = {
    "palette": ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B1F2B"],
    "figsize_wide": (9, 4.5),
    "figsize_square": (5.5, 4.5),
    "dpi": 160,
}


def apply_plot_style() -> None:
    """Configure matplotlib pour des figures homogènes."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
        }
    )


def ensure_dirs(*parts: str) -> Path:
    path = ANNEXE_ROOT.joinpath(*parts) if parts else ANNEXE_ROOT
    path.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    RAPPORT_DIR.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(fig, partie: str, filename: str, dpi: int | None = None) -> Path:
    out_dir = ensure_dirs(partie, "figures")
    path = out_dir / filename
    fig.savefig(path, dpi=dpi or FIG_STYLE["dpi"], bbox_inches="tight")
    plt.close(fig)
    return path


def save_metrics(partie: str, metrics: dict[str, Any], filename: str = "metrics.json") -> Path:
    out_dir = ensure_dirs(partie, "tableaux")
    path = out_dir / filename
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_table(partie: str, data: dict[str, Any] | pd.DataFrame, filename: str) -> Path:
    out_dir = ensure_dirs(partie, "tableaux")
    path = out_dir / filename
    if isinstance(data, pd.DataFrame):
        data.to_csv(path, index=True)
    else:
        pd.DataFrame([data]).to_csv(path, index=False)
    return path


def append_global_summary(entry: dict[str, Any]) -> Path:
    ensure_dirs()
    summary_path = ANNEXE_ROOT / "summary_global.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        data = []
    data.append(entry)
    summary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_path
