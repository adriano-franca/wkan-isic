"""Pré-processamento idêntico ao do MambaLiteUNet (dataprepare/prepare_ISIC2018.py + loader.py),
mas mantendo a divisão OFICIAL do ISIC 2018 (2594 treino / 100 validação / 1000 teste).

Diferenças em relação ao scripts/preprocess.py (data/):
  - imagem E máscara redimensionadas para 256x256 com interpolação bilinear
    (scipy.misc.imresize usava PIL bilinear), em vez de INTER_AREA / NEAREST;
  - máscara binarizada com > 0 (loader.py: mask > 0), em vez de > 127.
Uso (da raiz):  python -m scripts.preprocess_mlu   -> data_mlu/{train,val,test}.npz
"""
import numpy as np
from pathlib import Path
from PIL import Image

SIZE = 256
RAW, OUT = Path("raw"), Path("data_mlu")
OUT.mkdir(exist_ok=True)


def build(img_dir, gt_dir, out):
    paths = sorted(Path(img_dir).glob("ISIC_*.jpg"))
    assert paths, f"nenhuma imagem em {img_dir}"
    X, Y = [], []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        m = Image.open(Path(gt_dir) / f"{p.stem}_segmentation.png").convert("L")
        m = m.resize((SIZE, SIZE), Image.BILINEAR)
        X.append(np.asarray(im, np.uint8)); Y.append((np.asarray(m) > 0).astype(np.uint8))
    X, Y = np.stack(X), np.stack(Y)
    np.savez(out, x=X, y=Y, names=np.array([p.stem for p in paths]))
    print(f"{out}: {len(X)} imagens | x {X.shape} | fração média de lesão {Y.mean():.3f}")


for split, name in [("Training", "train"), ("Validation", "val"), ("Test", "test")]:
    build(RAW / f"ISIC2018_Task1-2_{split}_Input", RAW / f"ISIC2018_Task1_{split}_GroundTruth",
          OUT / f"{name}.npz")
