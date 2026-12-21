"""Figuras qualitativas do artigo (acertos e erros) para as 6 redes, a partir do cache de probabilidades.

Cada rede usa a semente de Dice mediano entre as três e o limiar escolhido na validação. As imagens saem de
regras fixas sobre o Dice médio das 6 redes (média das sementes): em cada grupo, a imagem cujo valor está mais
perto do alvo do grupo. Uso (da raiz): PYTHONPATH=. python scripts/figura_qualitativa.py
"""
import csv, types
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scripts.eval_extra import probs, pick
from scripts.analyze import metrics

E = "experiments/"
NETS = [("U-Net", "run_artigo/unet"), ("KAN-UNet", "run_artigo/kanunet"), ("W-UNet", "run_wave_bs32/wunet_db4"),
        ("WKAN-UNet", "run_artigo/wkanunet"), ("WKAN-UNet + AG", "run_atencao/wkanunet_ag"),
        ("WKAN-UNet + AR", "run_atencao/wkanunet_ra")]
FN, FP = (0, 114, 178), (230, 120, 0)            # azul e laranja (distinguíveis por daltônicos)
OUT = Path("figuras/qualitativa"); OUT.mkdir(parents=True, exist_ok=True)

A = types.SimpleNamespace(cache=E + "cache_probs", bs=16, data="data")
d = np.load("data/test.npz"); X, Y = d["x"], d["y"] > 0; Yv = np.load("data/val.npz")["y"] > 0
F = list(csv.DictReader(open(E + "analysis_artigo_ablacao/per_image.csv")))
names = [r["image"] for r in F]
col = lambda k: np.array([float(r[k]) for r in F])
area, borda, dE = col("area_frac"), col("touches_border") > 0, col("contrast_dE")

def dice(B): i = (B & Y).sum((1, 2)); return (2 * i + 1e-6) / (B.sum((1, 2)) + Y.sum((1, 2)) + 1e-6)

pred, D = {}, {}
for n, p in NETS:
    B = []
    for s in range(3):
        r = Path(f"{E}{p}_s{s}"); t = pick(probs(r, "val", False, A), Yv)[0]
        B.append(probs(r, "test", False, A) > t * 255)
    ds = np.array([dice(b) for b in B]); D[n] = ds.mean(0)
    k = int(np.argsort(ds.mean(1))[1]); pred[n] = B[k]
    print(f"{n}: seed {k} (Dice {100 * ds[k].mean():.2f})")
M = np.mean(list(D.values()), 0)                   # Dice médio das 6 redes
rel = {n: [metrics(pred[n][i].astype(np.uint8), Y[i].astype(np.uint8)) for i in range(len(Y))] for n in pred}
fp = np.mean([[m["fp_rel"] for m in rel[n]] for n in rel], 0); fn = np.mean([[m["fn_rel"] for m in rel[n]] for n in rel], 0)
used = set()
def choose(mask, val, target):
    idx = [i for i in np.where(mask)[0] if i not in used]
    i = min(idx, key=lambda i: abs(val[i] - target)); used.add(i); return i
q1, q2 = np.quantile(area, [1/3, 2/3]); lowc = dE <= np.nanquantile(dE, .25)
gain = D["W-UNet"] - D["U-Net"]
good = M >= np.quantile(M, .5)
g = [(lab, choose(m & good, M, np.median(M[m & good]))) for lab, m in
     [("Lesão pequena", area <= q1), ("Lesão média", (area > q1) & (area <= q2)), ("Lesão grande", area > q2)]]
top = gain >= np.quantile(gain, .95)
g.append(("Ganho da wavelet", choose(top, gain, np.median(gain[top]))))
bad = M < .8
sub, sup = bad & (fn > 2 * fp), bad & (fp > 2 * fn)
e = [(lab, choose(m, M, np.median(M[m]))) for lab, m in
     [("Baixo contraste", sub & lowc & ~borda), ("Toca a borda", sub & borda), ("Super-segmentação", sup),
      ("Falha grave", np.all([D[n] < .5 for n in D], 0))]]

def panel(i, n):
    im = X[i].astype(np.float32); P, G = pred[n][i], Y[i]
    for m, c in ((G & ~P, FN), (P & ~G, FP)): im[m] = .45 * im[m] + .55 * np.array(c)
    return im.astype(np.uint8)

def fig(rows, f):
    K = len(NETS) + 2
    fg, ax = plt.subplots(len(rows), K, figsize=(1.35 * K, 1.38 * len(rows) + .6), squeeze=False)
    for r, (lab, i) in enumerate(rows):
        for c in range(K):
            a = ax[r, c]; a.set_xticks([]); a.set_yticks([])
            [s.set_visible(False) for s in a.spines.values()]
            if c == 1: a.imshow(Y[i], cmap="gray", vmin=0, vmax=1)
            else:
                a.imshow(X[i] if c == 0 else panel(i, NETS[c - 2][0]))
            if c > 1:
                cs, _ = cv2.findContours(Y[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for q in cs:
                    q = np.vstack([q[:, 0], q[:1, 0]]); a.plot(q[:, 0], q[:, 1], color="black", lw=1.5); a.plot(q[:, 0], q[:, 1], color="white", lw=.8)
                a.set_xlim(-.5, 255.5); a.set_ylim(255.5, -.5)
                a.text(.97, .035, f"{100 * rel[NETS[c-2][0]][i]['dice']:.1f}".replace(".", ","), transform=a.transAxes,
                       ha="right", va="bottom", fontsize=9, fontweight="bold", color="white",
                       bbox=dict(facecolor="black", alpha=.7, edgecolor="none", pad=1.5))
            if r == 0: a.set_title(["Imagem", "Referência", *[n for n, _ in NETS]][c].replace("WKAN-UNet + ", "+ "), fontsize=10, fontweight="bold")
        ax[r, 0].set_ylabel(lab.replace("Ganho da ", "Ganho da\n").replace("Super-", "Super-\n"), fontsize=10, fontweight="bold")
        print(f"{f} | {lab}: {names[i]} área {area[i]:.2f} ΔE {dE[i]:.1f} borda {int(borda[i])} | Dice "
              + " ".join(f"{100 * rel[n][i]['dice']:.1f}" for n, _ in NETS))
    fg.legend(handles=[Line2D([], [], color="white", lw=3, label="contorno da referência"),
                       Patch(color=np.array(FN) / 255, label="lesão não marcada (FN)"),
                       Patch(color=np.array(FP) / 255, label="pele marcada como lesão (FP)")],
              loc="lower center", ncol=3, prop=dict(size=10, weight="bold"), frameon=True, facecolor="#cccccc", edgecolor="none")
    fg.tight_layout(rect=(0, .35 / (1.38 * len(rows) + .6), 1, .985), pad=.3, h_pad=.2, w_pad=.2)
    for x in ("pdf", "png"): fg.savefig(OUT / f"{f}.{x}", dpi=250)
    plt.close(fg)

print("grupos:", {"sub baixo contraste": int((sub & lowc & ~borda).sum()), "sub borda": int((sub & borda).sum()),
                  "super": int(sup.sum()), "falha em todas": int(np.all([D[n] < .5 for n in D], 0).sum()), "top5% ganho": int(top.sum())})
fig(g, "acertos"); fig(e, "erros")
