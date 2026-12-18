"""Gera <out>/{train,val,test}.npz a partir das imagens originais do ISIC 2018 em raw/.
Imagem: INTER_AREA; máscara: INTER_NEAREST e > 127. Com --size diferente de 256, cada npz também guarda
y256: a máscara em 256x256 (mesmo método do data/), usada para avaliar sempre contra as máscaras de 256.
Uso (da raiz):  python -m scripts.preprocess                          -> data/      (256)
                python -m scripts.preprocess --size 384 --out data_384
"""
import argparse, cv2, numpy as np
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=256); ap.add_argument("--out", default="data")
args = ap.parse_args()
SIZE = args.size
RAW, OUT = Path("raw"), Path(args.out)
OUT.mkdir(exist_ok=True)

def build(img_dir, gt_dir, out):
    paths = sorted(Path(img_dir).glob("ISIC_*.jpg"))
    assert paths, f"nenhuma imagem em {img_dir}"
    X, Y, Y256 = [], [], []
    for p in paths:
        gt = Path(gt_dir) / f"{p.stem}_segmentation.png"
        im, m = cv2.imread(str(p)), cv2.imread(str(gt), cv2.IMREAD_GRAYSCALE)
        assert im is not None and m is not None, f"falha ao ler {p.name}"
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        m0, m = m, cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        if SIZE != 256:
            Y256.append((cv2.resize(m0, (256, 256), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8))
        X.append(im); Y.append((m > 127).astype(np.uint8))
    X, Y = np.stack(X), np.stack(Y)
    np.savez(out, x=X, y=Y, **({"y256": np.stack(Y256)} if Y256 else {}))
    print(f"{out}: {len(X)} imagens | x {X.shape} | fração média de lesão {Y.mean():.3f}")

for split, name in [("Training", "train"), ("Validation", "val"), ("Test", "test")]:
    build(RAW / f"ISIC2018_Task1-2_{split}_Input",
          RAW / f"ISIC2018_Task1_{split}_GroundTruth",
          OUT / f"{name}.npz")