"""Tabelas LaTeX do artigo (6 redes, batch 32, limiar escolhido na validação).

Lê as métricas por semente de experiments/eval_artigo_bs32 e eval_atencao (results.json), calcula a HD95
por imagem a partir das probabilidades em cache (mesmo limiar de cada semente) e o IC 95% pareado por
bootstrap (Dice por imagem, média das sementes), como em scripts/analyze_exps.py.
Uso: PYTHONPATH=. python scripts/tabelas_artigo.py > experiments/tabelas_artigo.tex
"""
import json
from pathlib import Path
import numpy as np
from scripts.analyze import metrics, bootstrap_diff

E = Path("experiments")
NETS = [("U-Net", "run_artigo/unet", "eval_artigo_bs32"), ("KAN-UNet", "run_artigo/kanunet", "eval_artigo_bs32"),
        ("W-UNet", "run_wave_bs32/wunet_db4", "eval_artigo_bs32"), ("WKAN-UNet", "run_artigo/wkanunet", "eval_artigo_bs32"),
        ("WKAN-UNet + AG", "run_atencao/wkanunet_ag", "eval_atencao"),
        ("WKAN-UNet + AR", "run_atencao/wkanunet_ra", "eval_atencao")]
PARAMS = {"U-Net": "2,79", "KAN-UNet": "2,79", "W-UNet": "3,19", "WKAN-UNet": "3,19",
          "WKAN-UNet + AG": "3,21", "WKAN-UNet + AR": "3,24"}
ROWS = {"U-Net": "1", "KAN-UNet": "2", "W-UNet": "3", "WKAN-UNet": "4", "WKAN-UNet + AG": "5", "WKAN-UNet + AR": "6"}
COMP = [("KAN-UNet", "U-Net", "efeito da KAN"), ("W-UNet", "U-Net", "efeito da wavelet"),
        ("WKAN-UNet", "U-Net", "wavelet + KAN"), ("WKAN-UNet + AG", "WKAN-UNet", "attention gates"),
        ("WKAN-UNet + AR", "WKAN-UNet", "atenção reversa")]

G = np.load("data/test.npz")["y"].astype(bool)
res, dice_img = {}, {}
for name, prefix, ev in NETS:
    entry = next(r for r in json.load(open(E / ev / "results.json")) if r["name"] == name.replace("AR", "RA")
                 or r["name"] == name)
    seeds = entry["per_seed"]
    hd, dimg = [], []
    for s, ps in enumerate(seeds):
        run = f"experiments/{prefix}_s{s}"
        P = np.load(E / "cache_probs" / run.replace("/", "__") / "test.npy") > ps["thr"] * 255
        m = [metrics(p.astype(np.uint8), g.astype(np.uint8)) for p, g in zip(P, G)]
        hd.append(np.median([x["hd95"] for x in m]))
        dimg.append([x["dice"] for x in m])
        assert abs(100 * np.mean(dimg[-1]) - ps["dice"]) < 0.02, (run, np.mean(dimg[-1]), ps["dice"])
    for s, h in zip(seeds, hd):
        s["hd95"] = h
    res[name] = seeds
    dice_img[name] = np.mean(dimg, 0)


def ms(name, key, d=2):
    v = np.array([s[key] for s in res[name]])
    f = lambda x: f"{x:.{d}f}".replace(".", ",")
    return f(v.mean()), f(v.std(ddof=1))


def best(key, names, low=False):
    vals = {n: np.mean([s[key] for s in res[n]]) for n in names}
    return (min if low else max)(vals, key=vals.get)


cols = [("dice", "Dice", 2, False), ("iou", "IoU", 2, False), ("giou", "IoU$_g$", 2, False),
        ("dsc", "DSC$_g$", 2, False), ("acc", "AC$_g$", 2, False), ("se", "SE$_g$", 2, False),
        ("sp", "SP$_g$", 2, False), ("hd95", "HD95", 1, True)]
names = [n for n, *_ in NETS]
print(r"""% Gerado por scripts/tabelas_artigo.py; requer \usepackage{booktabs} (e \usepackage{graphicx} p/ o resizebox)
\begin{table}[ht]
\centering
\caption{Resultados no teste oficial do ISIC 2018 (1.000 imagens), média $\pm$ desvio padrão entre três
sementes, com o limiar escolhido na validação. Dice e IoU: média por imagem. Índice $g$: métricas globais,
somando os pixels de todo o teste. HD95: mediana por imagem, em pixels (imagens de $256 \times 256$).
Em negrito, o melhor valor de cada bloco.}
\label{tab:resultados}
\resizebox{\textwidth}{!}{%
\begin{tabular}{clc""" + "c" * len(cols) + r"""}
\toprule
\# & Rede & Parâm. & """ + " & ".join(c[1] for c in cols) + r""" \\
\midrule""")
for bi, block in enumerate((names[:4], names[3:])):
    if bi:
        print(r"\midrule")
    bests = {k: best(k, block, low) for k, _, _, low in cols}
    for n in block:
        cells = []
        for k, _, d, _ in cols:
            m, s = ms(n, k, d)
            cell = f"{m} $\\pm$ {s}"
            cells.append(f"\\textbf{{{m}}} $\\pm$ {s}" if bests[k] == n else cell)
        print(f"{ROWS[n]} & {n} & {PARAMS[n]}\\,M & " + " & ".join(cells) + r" \\")
print(r"""\bottomrule
\end{tabular}}
\end{table}
""")

print(r"""\begin{table}[ht]
\centering
\caption{Comparações planejadas: diferença pareada de Dice por imagem (em pontos percentuais), com o Dice de
cada imagem em média sobre as sementes, e IC 95\% por \emph{bootstrap} (10.000 reamostragens das 1.000
imagens de teste). Sementes à frente: em quantas das três sementes a variante supera a referência no Dice
médio. Em negrito, os intervalos inteiramente acima de zero.}
\label{tab:comparacoes}
\begin{tabular}{llccc}
\toprule
Comparação & Efeito medido & $\Delta$Dice & IC 95\% & Sementes à frente \\
\midrule""")
f = lambda x: f"{x:+.2f}".replace(".", ",").replace("-", "$-$")
for a, b, lab in COMP:
    m, lo, hi = (100 * v for v in bootstrap_diff(dice_img[a] - dice_img[b]))
    ahead = sum(sa["dice"] > sb["dice"] for sa, sb in zip(res[a], res[b]))
    ic = f"[{f(lo)}; {f(hi)}]"
    print(f"{ROWS[b]} $\\rightarrow$ {ROWS[a]} ({b} $\\rightarrow$ {a}) & {lab} & {f(m)} & "
          f"{chr(92) + 'textbf{' + ic + '}' if lo > 0 else ic} & {ahead}/3 \\\\")
print(r"""\bottomrule
\end{tabular}
\end{table}""")
