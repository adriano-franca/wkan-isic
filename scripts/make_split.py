"""Cria data_val400/: separa 400 imagens do treino oficial para validação (o teste não muda).
- estratificado pela área da lesão (10 faixas)
- imagens quase idênticas (miniatura 16x16 com correlação > 0.995) ficam no mesmo lado
- split fixo (seed 0), igual para todas as seeds de treino. Os IDs ficam em split.json
Uso (da raiz): python scripts/make_split.py"""
import json, os
from pathlib import Path
import cv2, numpy as np

SRC, OUT, N_VAL, SEED, SIM = Path("data"), Path("data_val400"), 400, 0, 0.995
assert not OUT.exists(), f"{OUT} já existe; apague antes de recriar"
d = np.load(SRC / "train.npz"); X, Y = d["x"], d["y"]
ids = [p.stem for p in sorted(Path("raw/ISIC2018_Task1-2_Training_Input").glob("ISIC_*.jpg"))]  # ordem do preprocess
n = len(X); assert len(ids) == n

t = np.stack([cv2.resize(x, (16, 16), interpolation=cv2.INTER_AREA) for x in X]).reshape(n, -1).astype(np.float32)
t -= t.mean(1, keepdims=True); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-8
parent = list(range(n))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i, j in zip(*np.where(np.triu(t @ t.T, 1) > SIM)):
    parent[find(i)] = find(j)
groups = {}
for i in range(n): groups.setdefault(find(i), []).append(i)
groups = list(groups.values())

area = Y.reshape(n, -1).mean(1)
order = sorted(groups, key=lambda g: area[g].mean())
rng = np.random.default_rng(SEED); val = []
for k, stratum in enumerate(np.array_split(np.arange(len(order)), 10)):
    target = round(N_VAL * (k + 1) / 10)                       # acumulado
    for gi in rng.permutation(stratum):
        if len(val) + len(order[gi]) <= target: val += order[gi]
val = np.array(sorted(val)); tr = np.setdiff1d(np.arange(n), val)
assert len(val) == N_VAL, len(val)

OUT.mkdir()
np.savez(OUT / "train.npz", x=X[tr], y=Y[tr]); np.savez(OUT / "val.npz", x=X[val], y=Y[val])
os.symlink(os.path.relpath(SRC / "test.npz", OUT), OUT / "test.npz")
json.dump(dict(seed=SEED, train=[ids[i] for i in tr], val=[ids[i] for i in val]), open(OUT / "split.json", "w"))
print(f"train {len(tr)} | val {len(val)} | área média {area[tr].mean():.4f} / {area[val].mean():.4f}")
print(f"grupos com >1 imagem: {sum(len(g) > 1 for g in groups)} | maior grupo: {max(map(len, groups))}")
