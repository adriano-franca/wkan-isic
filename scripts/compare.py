"""Junta os result.json de uma pasta de experimentos e mostra média ± desvio entre seeds por configuração.
Uso (da raiz): python -m scripts.compare [--runs experiments/run_v4]"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np

a = argparse.ArgumentParser(); a.add_argument("--runs", default="experiments/run_v4"); a = a.parse_args()
groups = defaultdict(list)
for f in sorted(Path(a.runs).glob("*/result.json")):
    r = json.load(open(f))
    groups[f"{r['variant']}{r.get('tag', '')}"].append(r)

def ms(rs, k):
    v = np.array([r[k] for r in rs if r.get(k) is not None]) * 100
    return f"{v.mean():6.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:4.2f}" if len(v) else "   -   "

print(f"{'config':34s} {'n':>2s} {'params':>7s} {'val dice':>14s} {'test dice@0.5':>14s} {'test dice@thr':>14s} {'test iou@0.5':>14s}")
for name, rs in sorted(groups.items(), key=lambda kv: -np.mean([r["test_dice"] for r in kv[1]])):
    print(f"{name:34s} {len(rs):2d} {rs[0]['params_M']:6.2f}M {ms(rs, 'val_dice'):>14s} "
          f"{ms(rs, 'test_dice'):>14s} {ms(rs, 'test_dice_thr'):>14s} {ms(rs, 'test_iou'):>14s}")
print("\nDiferenças menores que ~1 desvio padrão entre seeds não devem ser tratadas como ganho.")