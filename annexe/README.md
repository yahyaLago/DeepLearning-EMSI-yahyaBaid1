# Annexe expérimentale — Projet Deep Learning EMSI

Générée automatiquement par `py main.py` (modules `src/partie*.py`).

## Structure

```
annexe/
├── summary_global.json
├── partie1/
│   ├── figures/   courbe_initialisations.png, confusion_matrix_*.png
│   └── tableaux/  metrics.json, comparaison_initialisations.csv, classification_report_*.txt
├── partie2/
│   ├── figures/   courbe_mlp_vs_cnn.png, feature_maps.png
│   └── tableaux/  metrics.json, experiences_architecturales.csv
└── partie3/
    ├── figures/   perplexite_rnn_lstm_gru.png, courbe_seq2seq_loss.png
    └── tableaux/  metrics.json, perplexite_comparaison.csv
```

## Régénération

```powershell
cd c:\Users\YOGA\Desktop\CNN
py main.py
```

Les chiffres exportés alimentent `rapport/resultats_experimentaux.json` et le rapport scientifique.
