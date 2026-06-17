#!/usr/bin/env python
"""
Point d'entrée du projet Deep Learning EMSI.

Exécute les trois parties expérimentales, exporte l'annexe et produit
le fichier JSON utilisé pour compléter le rapport scientifique.

Exemples :
    py main.py
    py main.py --partie 2
    py main.py --epochs-mlp 45 --epochs-cnn 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import partie1_mlp, partie2_cnn, partie3_seq2seq
from src.experiment_io import ANNEXE_ROOT, RAPPORT_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline expérimental — MLP, CNN, RNN/Seq2Seq (EMSI)"
    )
    parser.add_argument(
        "--partie",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Limiter l'exécution à une seule partie",
    )
    parser.add_argument("--epochs-mlp", type=int, default=45, help="Époques Partie I")
    parser.add_argument("--epochs-cnn", type=int, default=10, help="Époques Partie II")
    parser.add_argument("--lm-epochs", type=int, default=3, help="Époques LM Partie III")
    parser.add_argument("--s2s-epochs", type=int, default=5, help="Époques Seq2Seq Partie III")
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Calculer les métriques sans écrire dans annexe/",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args()
    export = not args.no_export
    collected: dict = {}

    banner = "=" * 62
    print(banner)
    print("  PROJET DEEP LEARNING EMSI — pipeline expérimental")
    print(f"  Export annexe : {'oui' if export else 'non'} → {ANNEXE_ROOT}")
    print(banner)

    if args.partie in (None, 1):
        print("\n[1/3] MLP tabulaire — Breast Cancer Wisconsin")
        collected["partie1"] = partie1_mlp.run(export=export, epochs=args.epochs_mlp)

    if args.partie in (None, 2):
        print("\n[2/3] CNN — classification CIFAR-10")
        collected["partie2"] = partie2_cnn.run(export=export, epochs=args.epochs_cnn)

    if args.partie in (None, 3):
        print("\n[3/3] RNN / Seq2Seq — traduction EN→FR (ManyThings)")
        collected["partie3"] = partie3_seq2seq.run(
            export=export,
            lm_epochs=args.lm_epochs,
            s2s_epochs=args.s2s_epochs,
        )

    json_path = RAPPORT_DIR / "resultats_experimentaux.json"
    json_path.write_text(
        json.dumps(collected, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(f"\n{banner}")
    print("  Exécution terminée.")
    print(f"  • Métriques JSON : {json_path}")
    print(f"  • Annexe (figures/tableaux) : {ANNEXE_ROOT}")
    print(f"  • Rapport à compléter : {RAPPORT_DIR / 'rapport_scientifique.md'}")
    print(banner)


if __name__ == "__main__":
    main()
