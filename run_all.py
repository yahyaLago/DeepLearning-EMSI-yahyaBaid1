"""Simple runner to execute the three demo parts and save a combined summary."""
from pathlib import Path
import sys
import json

# Ensure repo root is on sys.path so `src` imports work
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

def safe_import(module_name: str, attr: str = 'run'):
    try:
        mod = __import__(module_name, fromlist=[attr])
        return getattr(mod, attr)
    except Exception as e:
        print(f"Could not import {module_name}: {e}")
        return None

def main():
    results = {}
    # Import run functions
    run_mlp = safe_import('src.partie1_mlp')
    run_cnn = safe_import('src.partie2_cnn')
    run_s2s = safe_import('src.partie3_seq2seq')

    if run_mlp:
        print('Running MLP (Partie I) — short run')
        try:
            results['partie1'] = run_mlp(export=True, epochs=10)
        except Exception as e:
            print('Error during MLP run:', e)

    if run_cnn:
        print('Running CNN (Partie II) — short run')
        try:
            results['partie2'] = run_cnn(export=True, epochs=5)
        except Exception as e:
            print('Error during CNN run:', e)

    if run_s2s:
        print('Running Seq2Seq (Partie III) — short run')
        try:
            results['partie3'] = run_s2s(export=True, lm_epochs=1, s2s_epochs=2)
        except Exception as e:
            print('Error during Seq2Seq run:', e)

    out_dir = ROOT / 'rapport'
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / 'results_summary.json'
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f'Wrote summary to {out_file}')

if __name__ == '__main__':
    main()
