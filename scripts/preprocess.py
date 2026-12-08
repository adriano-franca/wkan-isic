import cv2, numpy as np
from pathlib import Path

SIZE = 256
RAW, OUT = Path("raw"), Path("data")
OUT.mkdir(exist_ok=True)

def build(img_dir, gt_dir, out):
    paths = sorted(Path(img_dir).glob("ISIC_*.jpg"))
    assert paths, f"nenhuma imagem em {img_dir}"
    X, Y = [], []
    for p in paths:
        gt = Path(gt_dir) / f"{p.stem}_segmentation.png"
        im, m = cv2.imread(str(p)), cv2.imread(str(gt), cv2.IMREAD_GRAYSCALE)
        assert im is not None and m is not None, f"falha ao ler {p.name}"
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        X.append(im); Y.append((m > 127).astype(np.uint8))
    X, Y = np.stack(X), np.stack(Y)
    np.savez(out, x=X, y=Y)
    print(f"{out}: {len(X)} imagens | x {X.shape} | fração média de lesão {Y.mean():.3f}")

for split, name in [("Training", "train"), ("Validation", "val"), ("Test", "test")]:
    build(RAW / f"ISIC2018_Task1-2_{split}_Input",
          RAW / f"ISIC2018_Task1_{split}_GroundTruth",
          OUT / f"{name}.npz")