"""Cria data_full/ para o retreino final: treino = treino (2194) + validação (400) do data_val400
+ validação oficial do ISIC 2018 (100) = 2694 imagens. O teste (1000) não muda e não entra no treino.
Uso (da raiz): python scripts/make_full.py"""
import json, os
from pathlib import Path
import numpy as np

OUT = Path("data_full")
assert not OUT.exists(), f"{OUT} já existe; apague antes de recriar"
a, b, c = (np.load(p) for p in ("data_val400/train.npz", "data_val400/val.npz", "data/val.npz"))
X = np.concatenate([a["x"], b["x"], c["x"]]); Y = np.concatenate([a["y"], b["y"], c["y"]])
s = json.load(open("data_val400/split.json"))
off = [p.stem for p in sorted(Path("raw/ISIC2018_Task1-2_Validation_Input").glob("ISIC_*.jpg"))]
ids = s["train"] + s["val"] + off
assert len(ids) == len(X) == len(set(ids)) == 2694, (len(ids), len(X), len(set(ids)))
OUT.mkdir()
np.savez(OUT / "train.npz", x=X, y=Y)
os.symlink(os.path.relpath("data/test.npz", OUT), OUT / "test.npz")
json.dump(dict(train=ids, origem="data_val400 train+val + ISIC2018 Validation oficial"), open(OUT / "split.json", "w"))
print(f"train {len(X)} | test -> data/test.npz")
