Project packaging and run instructions

This repository contains three demo experiments:
- `src/partie1_mlp.py` (Breast Cancer — MLP)
- `src/partie2_cnn.py` (CIFAR-10 — CNN)
- `src/partie3_seq2seq.py` (fra-eng — Seq2Seq)

Quick setup (Windows PowerShell):

1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Run all experiments (small epochs by default)

```powershell
python run_all.py
```

Outputs
- Figures, tables and metrics are saved by the scripts in `annexe/partieX` folders and `checkpoints/`.
- A combined JSON summary is written to `rapport/results_summary.json`.

Notes
- Adjust epochs inside `run_all.py` before running if you want longer training.
- If GPU is available, PyTorch will use it automatically.
