"""
Análise de erros de vários experimentos, juntando os seeds. Reaproveita as funções do analyze.py,
mas aceita qualquer pasta de experimento com um rótulo legível (sem depender dos nomes das variantes).

Cada modelo é "rótulo=prefixo"; as pastas analisadas são <prefixo>_s<seed> (com best.pt e config.json).

As probabilidades vêm do cache do eval_extra.py (<cache>/<run>/{val,test}[_tta].npy), calculadas só se faltarem.
Com --thr val, o limiar de cada run (e de cada ensemble) é escolhido na validação com a grade de train.THRS
(0,30 a 0,80) e todas as métricas, mosaicos e comparações usam esse limiar; o padrão é 0,5.

Uso (da raiz do projeto):
    python -m scripts.analyze_exps --tta                          # os últimos experimentos (DEFAULT abaixo)
    python -m scripts.analyze_exps --tta --thr val                # limiar escolhido na validação
    python -m scripts.analyze_exps --model "A=experiments/run_x/wunet" --model "B=experiments/run_y/unet" --tta

O primeiro modelo é a referência das comparações pareadas (ou use --ref).

Saídas em <out>/:
    summary.txt                 relatório agregado dos seeds (média ± desvio entre seeds)
    per_image.csv               uma linha por imagem: características + dice de cada modelo/seed
    worst_<rótulo>_s<seed>.png  piores casos (verde = GT, vermelho = predição)
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np, cv2, torch
from scripts.analyze import (metrics, postprocess, image_features, failure_type, mosaic,
                             load_names, bootstrap_diff, spearman, SPLIT_DIR)

DEFAULT = ["R18+IWT=experiments/run_encoder/wunet_r18",
           "R18 sem wavelet=experiments/run_encoder/unet_r18",
           "R18 sem pré-treino=experiments/run_encoder/wunet_r18rand",
           "R18+DWT+IWT=experiments/run_encdwt/wunet_r18_dwtiwt",
           "W-UNet db4=experiments/run_wave_bs32/wunet_db4"]
THRS = (0.3, 0.4, 0.5, 0.6, 0.7)


def slug(s):
    return re.sub(r"[^A-Za-z0-9+-]+", "_", s).strip("_")


def dice_fast(B, Y):
    """Dice por imagem (N,) com a mesma fórmula do train.py; B e Y binários (N,H,W)."""
    tp = (B & Y).sum((1, 2)).astype(np.float64)
    return (2 * tp + 1e-6) / (B.sum((1, 2)) + Y.sum((1, 2)) + 1e-6)


def global_metrics(B, Y):
    """Matriz de confusão somando todos os pixels (como o MambaLiteUNet), em %."""
    tp = float((B & Y).sum()); fp = float(B.sum()) - tp; fn = float(Y.sum()) - tp
    tn = B.size - tp - fp - fn
    return dict(iou=100 * tp / (tp + fp + fn), dsc=100 * 2 * tp / (2 * tp + fp + fn),
                acc=100 * (tp + tn) / B.size, sp=100 * tn / (tn + fp), se=100 * tp / (tp + fn))


def ms(v, f="{:.2f}"):
    v = np.asarray(v, float)
    return (f + " ± " + f).format(v.mean(), v.std()) if len(v) > 1 else f.format(v.mean())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", action="append", help='"rótulo=prefixo" (repita); padrão: últimos experimentos')
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--ref", default=None, help="rótulo da referência (padrão: o primeiro)")
    a.add_argument("--data", default="data"); a.add_argument("--raw", default="raw")
    a.add_argument("--split", default="test", choices=SPLIT_DIR)
    a.add_argument("--tta", action="store_true", help="avalia também com TTA diedral (8x) e ensemble+TTA")
    a.add_argument("--bad", type=float, default=0.8, help="dice abaixo disso conta como falha")
    a.add_argument("--worst", type=int, default=24); a.add_argument("--bs", type=int, default=16)
    a.add_argument("--out", default="experiments/analysis_exps")
    a.add_argument("--thr", default="0.5", help='"0.5" (ou outro valor fixo) ou "val" (escolhido na validação)')
    a.add_argument("--cache", default="experiments/cache_probs")
    a = a.parse_args()
    from scripts.eval_extra import probs, pick           # import aqui: o eval_extra importa este módulo
    Yv = np.load(f"{a.data}/val.npz")["y"].astype(bool)
    def thr_for(run, tta):                               # limiar do run: fixo ou escolhido na validação
        return pick(probs(run, "val", tta, a), Yv)[0] if a.thr == "val" else float(a.thr)

    models = [m.split("=", 1) for m in (a.model or DEFAULT)]
    labels = [l for l, _ in models]
    ref = a.ref or labels[0]
    assert ref in labels, f"--ref {ref} não está entre {labels}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    npz = np.load(f"{a.data}/{a.split}.npz"); X, Y = npz["x"], npz["y"].astype(np.uint8)
    Yb = Y.astype(bool); N = len(X)
    names = load_names(a.raw, a.split, N)

    print("calculando características das imagens...")
    feats = [image_features(X[i], Y[i]) for i in range(N)]

    R = {l: {} for l in labels}          # R[rótulo][seed] = métricas
    ENS = {}                             # somas das probabilidades p/ ensemble dos seeds
    checks = []
    for label, prefix in models:
        for s in a.seeds:
            run = Path(f"{prefix}_s{s}")
            if not (run / "best.pt").exists():
                print(f"[pulando] {run}/best.pt não existe"); continue
            print(f"{label} seed {s}{' (+TTA)' if a.tta else ''}...")
            P = probs(run, a.split, False, a); t = thr_for(run, False)
            B = P > t * 255
            r = dict(base=[metrics(B[i].astype(np.uint8), Y[i]) for i in range(N)],
                     pp=dice_fast(np.stack([postprocess(B[i].astype(np.uint8)) for i in range(N)]).astype(bool), Yb),
                     sweep={t: dice_fast(P > round(t * 255 - 0.5), Yb).mean() for t in THRS},
                     glob=global_metrics(B, Yb), thr=t)
            r["dice"] = np.array([x["dice"] for x in r["base"]])
            e = ENS.setdefault(label, dict(n=0, p=np.zeros(P.shape, np.uint16), t=np.zeros(P.shape, np.uint16),
                                           vp=np.zeros(Yv.shape, np.uint16), vt=np.zeros(Yv.shape, np.uint16)))
            e["n"] += 1; e["p"] += P
            if a.thr == "val": e["vp"] += probs(run, "val", False, a)
            if a.tta:
                Pt = probs(run, a.split, True, a); tt = thr_for(run, True)
                r["tta"] = dice_fast(Pt > tt * 255, Yb); r["tta_glob"] = global_metrics(Pt > tt * 255, Yb)
                e["t"] += Pt
                if a.thr == "val": e["vt"] += probs(run, "val", True, a)
            rj = run / "result.json"
            if rj.exists() and a.split == "test":
                want, got = json.load(open(rj))["test_dice"], dice_fast(P > 127.5, Yb).mean()   # sempre a 0,5
                checks.append(f"  {label} s{s}: result.json {want:.4f} | recalculado {got:.4f}"
                              + ("  ok" if abs(want - got) <= 2e-3 else "   <-- NÃO BATE"))
            cv2.imwrite(str(out / f"worst_{slug(label)}_s{s}.png"),
                        mosaic(X, Y, B.astype(np.uint8), r["dice"], names, np.argsort(r["dice"])[:a.worst]))
            R[label][s] = r

    labels = [l for l in labels if R[l]]
    if not labels: raise SystemExit("nenhum checkpoint encontrado")
    if ref not in labels: ref = labels[0]
    Dm = {l: np.mean([R[l][s]["dice"] for s in R[l]], 0) for l in labels}      # dice por imagem, média dos seeds
    w = max(len(l) for l in labels) + 2

    L = []
    def p(s=""): L.append(s); print(s)
    lim = "limiar escolhido na validação (grade 0,30-0,80)" if a.thr == "val" else f"limiar {a.thr}"
    p(f"=== {a.split} | {N} imagens | seeds {a.seeds} | média ± desvio entre seeds | {lim} ===\n")
    for l, pre in models:
        if l in labels: p(f"  {l:{w}s} {pre}_s{{{','.join(map(str, R[l]))}}} | limiar "
                          + "/".join(f"{R[l][s]['thr']:.2f}" for s in R[l]))
    if checks:
        p("\nConferência com result.json:"); [p(c) for c in checks]

    p("\nMétricas (dice/iou = média por imagem; IoU/DSC/AC/SP/SE globais = soma de pixels, como o MambaLiteUNet):")
    p(f"  {'modelo':{w}s} {'dice':>15s} {'iou':>15s} {'IoU glob':>15s} {'DSC glob':>15s}   AC     SP     SE   | hd95 med | FP/lesão FN/lesão | >1 comp")
    for l in labels:
        rs = list(R[l].values()); G = lambda k: [r["glob"][k] for r in rs]
        p(f"  {l:{w}s} {ms([r['dice'].mean() * 100 for r in rs]):>15s} "
          f"{ms([np.mean([x['iou'] for x in r['base']]) * 100 for r in rs]):>15s} {ms(G('iou')):>15s} {ms(G('dsc')):>15s} "
          f"{np.mean(G('acc')):6.2f} {np.mean(G('sp')):6.2f} {np.mean(G('se')):6.2f} | "
          f"{np.mean([np.median([x['hd95'] for x in r['base']]) for r in rs]):6.1f}px | "
          f"{np.mean([np.mean([x['fp_rel'] for x in r['base']]) for r in rs]) * 100:6.1f}% "
          f"{np.mean([np.mean([x['fn_rel'] for x in r['base']]) for r in rs]) * 100:6.1f}%  | "
          f"{np.mean([np.mean([x['n_comp'] > 1 for x in r['base']]) for r in rs]) * 100:4.1f}%")
    p("  FP/lesão e FN/lesão: área marcada a mais / perdida, relativa à área da lesão (média por imagem).")

    p("\nGanhos sem treinar (dice médio por imagem | IoU global):")
    for l in labels:
        rs = list(R[l].values()); base = np.mean([r["dice"].mean() for r in rs]) * 100
        e = ENS[l]
        ens_t = lambda v: pick(v / e["n"], Yv)[0] if a.thr == "val" else float(a.thr)
        Ep = (e["p"] / e["n"]) > ens_t(e["vp"]) * 255
        line = (f"  {l:{w}s} single {base:.2f} | maior componente {np.mean([r['pp'].mean() for r in rs]) * 100 - base:+.2f}"
                f" | ensemble {e['n']} seeds {dice_fast(Ep, Yb).mean() * 100:.2f} (IoU glob {global_metrics(Ep, Yb)['iou']:.2f})")
        if a.tta:
            Et = (e["t"] / e["n"]) > ens_t(e["vt"]) * 255
            line += (f" | TTA {np.mean([r['tta'].mean() for r in rs]) * 100 - base:+.2f}"
                     f" (IoU glob {np.mean([r['tta_glob']['iou'] for r in rs]):.2f})"
                     f" | ensemble+TTA {dice_fast(Et, Yb).mean() * 100:.2f} (IoU glob {global_metrics(Et, Yb)['iou']:.2f})")
        p(line)
    p("  (o ensemble usa todos os seeds disponíveis; compare-o com o single, não com a média dos seeds de outro modelo)")

    p("\nDice por limiar (DIAGNÓSTICO: escolha o limiar na validação, nunca no teste):")
    for l in labels:
        p(f"  {l:{w}s} " + " | ".join(f"{t}: {np.mean([R[l][s]['sweep'][t] for s in R[l]]) * 100:.2f}" for t in THRS))

    p("\nDe onde vem a perda de dice (pontos de dice médio perdidos por faixa do dice da imagem):")
    edges = [0, 0.5, 0.8, 1.01]
    p(f"  {'modelo':{w}s} {'perda total':>12s} {'<0.5':>14s} {'0.5-0.8':>14s} {'>=0.8':>14s}")
    for l in labels:
        cols = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            c = [(1 - R[l][s]["dice"])[(R[l][s]["dice"] >= lo) & (R[l][s]["dice"] < hi)].sum() / N * 100 for s in R[l]]
            n = [((R[l][s]["dice"] >= lo) & (R[l][s]["dice"] < hi)).sum() for s in R[l]]
            cols.append(f"{np.mean(c):5.2f} ({np.mean(n):4.0f} img)")
        p(f"  {l:{w}s} {np.mean([(1 - R[l][s]['dice']).mean() * 100 for s in R[l]]):12.2f} " + " ".join(f"{c:>14s}" for c in cols))

    p(f"\nTipos de falha (dice < {a.bad}), média entre seeds:")
    for l in labels:
        cnt, cost = {}, {}
        for s, r in R[l].items():
            for x in r["base"]:
                t = failure_type(x, a.bad)
                if t == "ok": continue
                cnt[t] = cnt.get(t, 0) + 1 / len(R[l]); cost[t] = cost.get(t, 0) + (1 - x["dice"]) / N / len(R[l])
        p(f"  {l}: " + "; ".join(f"{t}: {cnt[t]:.0f} img ({cost[t] * 100:.2f} pp)" for t in sorted(cnt)))

    p("\nDice médio por faixa de característica (dice por imagem já com média dos seeds; Q1 = menor quartil):")
    p(f"  'perda' = fração da perda total de {ref} que está nesse grupo")
    for f in feats[0]:
        vals = np.array([x[f] for x in feats], float)
        if f == "touches_border":
            groups = [("não", vals == 0), ("sim", vals == 1)]
        elif f == "gt_components":
            groups = [("1", vals <= 1), (">1", vals > 1)]
        else:
            q = np.nanquantile(vals, [0.25, 0.5, 0.75]); b = np.digitize(vals, q)
            groups = [(f"Q{j + 1}≤{np.nanquantile(vals, (j + 1) / 4):.3g}", (b == j) & ~np.isnan(vals)) for j in range(4)]
        p(f"  {f}  (spearman c/ dice: " + ", ".join(f"{l} {spearman(vals, Dm[l]):+.2f}" for l in labels) + ")")
        for lbl, msk in groups:
            if msk.sum() == 0: continue
            p(f"    {lbl:14s} n={msk.sum():4d} | " + " | ".join(f"{l} {Dm[l][msk].mean() * 100:.2f}" for l in labels)
              + f" | perda {(1 - Dm[ref][msk]).sum() / (1 - Dm[ref]).sum() * 100:.0f}%")

    p(f"\nComparações pareadas contra {ref}:")
    p("  por seed = diferença do dice médio no mesmo seed; IC 95% bootstrap sobre as imagens (dice médio dos seeds)")
    for l in labels:
        if l == ref: continue
        common = [s for s in R[l] if s in R[ref]]
        ds = [(R[l][s]["dice"].mean() - R[ref][s]["dice"].mean()) * 100 for s in common]
        m, lo, hi = bootstrap_diff(Dm[l] - Dm[ref])
        p(f"  {l:{w}s} {m * 100:+.2f} pp [{lo * 100:+.2f}, {hi * 100:+.2f}] | por seed "
          + " ".join(f"{d:+.2f}" for d in ds) + f" ({sum(d > 0 for d in ds)}/{len(ds)} à frente)"
          + f" | melhor em {np.mean(Dm[l] > Dm[ref]) * 100:.0f}% das imagens")

    allD = np.stack([Dm[l] for l in labels])
    rf = np.stack([R[ref][s]["dice"] for s in R[ref]])
    p(f"\nFalhas persistentes ({ref}):")
    p(f"  imagens com dice < 0.5 em todos os seeds: {(rf < 0.5).all(0).sum()} | em algum seed: {(rf < 0.5).any(0).sum()}")
    p(f"  imagens com dice médio < 0.5 em TODOS os modelos: {(allD < 0.5).all(0).sum()} (candidatas a rótulo ruim/ambíguo)")
    p(f"  oráculo (melhor modelo em cada imagem): {allD.max(0).mean() * 100:.2f} | {ref}: {Dm[ref].mean() * 100:.2f}")

    p(f"\n{a.worst} piores imagens de {ref} (dice médio dos seeds):")
    p(f"  {'imagem':14s} {ref[:10]:>10s} " + " ".join(f"{l[:10]:>10s}" for l in labels if l != ref)
      + "   área  ΔE  borda  FP/lesão FN/lesão")
    for i in np.argsort(Dm[ref])[:a.worst]:
        fp = np.mean([R[ref][s]["base"][i]["fp_rel"] for s in R[ref]]); fn = np.mean([R[ref][s]["base"][i]["fn_rel"] for s in R[ref]])
        p(f"  {names[i]:14s} {Dm[ref][i]:10.3f} " + " ".join(f"{Dm[l][i]:10.3f}" for l in labels if l != ref)
          + f"   {feats[i]['area_frac']:.2f} {feats[i]['contrast_dE']:4.0f} {feats[i]['touches_border']:4d}  {fp:8.2f} {fn:8.2f}")

    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    fk = list(feats[0])
    with open(out / "per_image.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image"] + fk + [f"{l}_dice_s{s}" for l in labels for s in R[l]] + [f"{l}_dice_mean" for l in labels])
        for i in range(N):
            wr.writerow([names[i]] + [feats[i][f] for f in fk] + [R[l][s]["dice"][i] for l in labels for s in R[l]]
                        + [Dm[l][i] for l in labels])
    print(f"\nsalvo em {out}/")


if __name__ == "__main__":
    main()
