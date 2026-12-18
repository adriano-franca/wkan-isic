"""
Análise de erros por imagem das variantes treinadas (runs/<variant>_s<seed>/best.pt).

Uso (da raiz do projeto):
    python -m scripts.analyze --data data --runs experiments/run_v4 --seed 0 --split test --raw raw --tta
    python -m scripts.analyze --tag _attn1 ...      # analisa runs/<variant>_attn1_s0

Saídas em analysis/<split>_s<seed>/:
    per_image.csv         uma linha por imagem: características da imagem + métricas de cada variante
    summary.txt           Dice por faixa de cada característica, tipos de falha, comparações pareadas,
                          ganho de TTA e cobertura do grid das camadas KAN
    worst_<variant>.png   mosaico dos piores casos (verde = GT, vermelho = predição)
"""
import argparse, csv
from pathlib import Path
import numpy as np, cv2, torch
from torch.utils.data import DataLoader
import json
from dataset import ISICDataset
from model import KANLinear, VARIANTS, build_model
SPLIT_DIR = {"train": "Training", "val": "Validation", "test": "Test"}
K3 = np.ones((3, 3), np.uint8)


# ----------------------------------------------------------------------------- predição
@torch.no_grad()
def predict(model, loader, dev, tta):
    """Probabilidades (N,H,W) em uint8 (0-255), na resolução da máscara do loader. Com tta: média das 8
    transformações diedrais (rot90 x flip), as mesmas que o treino já usa como augmentation."""
    from train import to_mask_size                     # logit -> tamanho da máscara (no-op se já for igual)
    out = []
    for x, y in loader:
        x = x.to(dev)
        prob = lambda z: torch.sigmoid(to_mask_size(model(z), y))
        if tta:
            p = 0
            for k in range(4):
                for f in (False, True):
                    xt = torch.rot90(x, k, (2, 3))
                    xt = xt.flip(3) if f else xt
                    o = prob(xt)
                    o = o.flip(3) if f else o
                    p = p + torch.rot90(o, -k, (2, 3))
            p = p / 8
        else:
            p = prob(x)
        out.append((p[:, 0] * 255).round().to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def attach_kan_hooks(model):
    """Mede quanto da entrada de cada KANLinear cai fora do grid.
    core = faixa onde as B-splines formam partição da unidade (grid_range);
    ext  = faixa estendida; fora dela TODAS as bases são zero e só o ramo SiLU atua."""
    stats, hooks = {}, []
    for name, m in model.named_modules():
        if isinstance(m, KANLinear):
            g, o = m.grid[0], m.order
            s = stats[name] = dict(n=0, out_core=0, out_ext=0, s1=0.0, s2=0.0,
                                   lims=(g[o].item(), g[-o - 1].item(), g[0].item(), g[-1].item()))
            def hook(mod, inp, s=s):
                x = inp[0].detach().float()
                lo, hi, elo, ehi = s["lims"]
                s["n"] += x.numel()
                s["out_core"] += ((x < lo) | (x > hi)).sum().item()
                s["out_ext"] += ((x < elo) | (x > ehi)).sum().item()
                s["s1"] += x.sum().item(); s["s2"] += (x * x).sum().item()
            hooks.append(m.register_forward_pre_hook(hook))
    return stats, hooks


# ----------------------------------------------------------------------------- métricas
def boundary(m):
    # borda da imagem conta como zero: uma máscara que ocupa a imagem toda ainda tem contorno
    # (sem isso o distanceTransform não acha nenhum pixel de contorno e devolve FLT_MAX)
    e = cv2.erode(np.pad(m, 1), K3)[1:-1, 1:-1]
    return m - e


def postprocess(m, min_rel=0.1):
    """Remove componentes < min_rel da maior e preenche buracos."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1: return m
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = (np.isin(lab, 1 + np.where(areas >= min_rel * areas.max())[0])).astype(np.uint8)
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m); cv2.drawContours(out, cs, -1, 1, -1)
    return out


def dist_to(mask_boundary):
    """Distância (px) de cada pixel até o pixel de contorno mais próximo."""
    return cv2.distanceTransform((mask_boundary == 0).astype(np.uint8), cv2.DIST_L2, 5)


def metrics(p, g):
    tp = int((p & g).sum()); ps, gs = int(p.sum()), int(g.sum())
    fp, fn = ps - tp, gs - tp
    r = dict(dice=(2 * tp + 1e-6) / (ps + gs + 1e-6),          # mesma fórmula do train.py
             iou=(tp + 1e-6) / (ps + gs - tp + 1e-6),
             fp_rel=fp / max(gs, 1), fn_rel=fn / max(gs, 1),
             n_comp=cv2.connectedComponents(p)[0] - 1)
    err = (p ^ g).astype(bool)
    bg = boundary(g)
    # fração dos pixels errados que estão a <=3 px do contorno real: alto = erro "de contorno"
    r["err_near_contour"] = float((dist_to(bg)[err] <= 3).mean()) if err.any() else 1.0
    if ps == 0 or gs == 0:
        r["hd95"] = float(np.hypot(*p.shape))
    else:
        bp = boundary(p)
        d = np.concatenate([dist_to(bg)[bp > 0], dist_to(bp)[bg > 0]])
        r["hd95"] = float(np.percentile(d, 95))
    return r


def image_features(img, g):
    """Características da imagem/lesão para estratificar o erro (img RGB uint8, g 0/1)."""
    H, W = g.shape
    f = {"area_frac": g.mean(),
         "touches_border": int(g[0].any() or g[-1].any() or g[:, 0].any() or g[:, -1].any()),
         "gt_components": cv2.connectedComponents(g)[0] - 1}
    # contraste lesão x pele ao redor (ΔE em Lab)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255; lab[..., 1:] -= 128
    ring = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) - g
    f["contrast_dE"] = (float(np.linalg.norm(lab[g > 0].mean(0) - lab[ring > 0].mean(0)))
                        if ring.any() and g.any() else np.nan)
    # pelos: black-hat realça estruturas finas e escuras
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    f["hair"] = float((bh > 15).mean())
    # cantos escuros (vinheta do dermatoscópio): fora do círculo inscrito
    yy, xx = np.mgrid[:H, :W]
    outside = np.hypot(yy - H / 2, xx - W / 2) > min(H, W) / 2
    v = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2]
    f["dark_corners"] = float((v[outside] < 50).mean())
    # irregularidade do contorno: perímetro²/(4π·área) = 1 para um círculo
    cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cs:
        c = max(cs, key=cv2.contourArea); a = cv2.contourArea(c)
        f["irregularity"] = cv2.arcLength(c, True) ** 2 / (4 * np.pi * a) if a > 0 else np.nan
    else:
        f["irregularity"] = np.nan
    return f


def failure_type(r, bad):
    if r["dice"] >= bad: return "ok"
    if r["dice"] < 0.5: return "falha grave (dice<0.5)"
    if r["err_near_contour"] > 0.7: return "contorno impreciso"
    if r["fn_rel"] > 2 * r["fp_rel"]: return "sub-segmentação (FN)"
    if r["fp_rel"] > 2 * r["fn_rel"]: return "super-segmentação (FP)"
    return "misto"


# ----------------------------------------------------------------------------- relatórios
def spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 3: return np.nan
    def rank(v):                                    # postos médios em empates (ex.: variáveis 0/1)
        u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        return (start + (cnt - 1) / 2)[inv]
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0: return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def bootstrap_diff(d, B=10000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def mosaic(X, Y, P, D, names, idx, cols=6):
    tiles = []
    for i in idx:
        t = cv2.cvtColor(X[i], cv2.COLOR_RGB2BGR).copy()
        for m, col in ((Y[i], (0, 255, 0)), (P[i], (0, 0, 255))):
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t, cs, -1, col, 2)
        cv2.rectangle(t, (0, 0), (t.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(t, f"{names[i]}  dice {D[i]:.3f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])


def load_names(raw, split, n):
    if raw:
        d = Path(raw) / f"ISIC2018_Task1-2_{SPLIT_DIR[split]}_Input"
        paths = sorted(d.glob("ISIC_*.jpg"))            # mesma ordem do preprocess.py
        if len(paths) == n: return [p.stem for p in paths]
        print(f"[aviso] {d}: {len(paths)} arquivos, esperado {n}; usando índices")
    return [f"#{i}" for i in range(n)]


# ----------------------------------------------------------------------------- main
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--runs", default="runs")
    a.add_argument("--raw", default=None, help="pasta raw/ do preprocess.py (para nomes ISIC_xxx)")
    a.add_argument("--split", default="test", choices=SPLIT_DIR)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--C", type=int, default=32)
    a.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    a.add_argument("--tta", action="store_true", help="avalia também com TTA diedral (8x)")
    a.add_argument("--bad", type=float, default=0.8, help="dice abaixo disso conta como falha")
    a.add_argument("--worst", type=int, default=24); a.add_argument("--bs", type=int, default=16)
    a.add_argument("--tag", default="", help="mesmo --tag usado no train.py")
    a.add_argument("--out", default="analysis")
    a = a.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out) / f"{a.split}{a.tag}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    npz = np.load(f"{a.data}/{a.split}.npz"); X, Y = npz["x"], npz["y"].astype(np.uint8)
    names = load_names(a.raw, a.split, len(X))

    print("calculando características das imagens...")
    feats = [image_features(X[i], Y[i]) for i in range(len(X))]
    res, preds, kan_lines, sweep, checks = {}, {}, [], {}, []

    for v in a.variants:
        run = Path(a.runs) / f"{v}{a.tag}_s{a.seed}"
        ckpt = run / "best.pt"
        if not ckpt.exists():
            print(f"[pulando] {ckpt} não existe"); continue
        cfg = json.load(open(run / "config.json")) if (run / "config.json").exists() else {"variant": v, "C": a.C}
        model = build_model(cfg).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True)); model.eval()
        loader = DataLoader(ISICDataset(a.data, a.split, False, cfg.get("color_constancy", False)),
                            a.bs, shuffle=False, num_workers=2)
        stats, hooks = attach_kan_hooks(model)
        print(f"{v}: predizendo...")
        P = predict(model, loader, dev, tta=False)
        for h in hooks: h.remove()
        for name, s in stats.items():
            mu = s["s1"] / s["n"]; sd = (s["s2"] / s["n"] - mu ** 2) ** 0.5
            lo, hi, elo, ehi = s["lims"]
            kan_lines.append(f"  {v:9s} {name:28s} média {mu:+.2f} desvio {sd:.2f} | "
                             f"fora de [{lo:.1f},{hi:.1f}]: {100 * s['out_core'] / s['n']:5.1f}% | "
                             f"fora de [{elo:.1f},{ehi:.1f}] (spline=0): {100 * s['out_ext'] / s['n']:5.1f}%")
        B = (P > 127).astype(np.uint8)                        # limiar 0.5
        preds[v] = B
        res[v] = [metrics(B[i], Y[i]) for i in range(len(X))]
        res[v + "+pp"] = [metrics(postprocess(B[i]), Y[i]) for i in range(len(X))]
        sweep[v] = {t: np.mean([metrics((P[i] > round(t * 255 - 0.5)).astype(np.uint8), Y[i])["dice"]
                                for i in range(len(X))]) for t in (0.3, 0.4, 0.5, 0.6)}
        rj = run / "result.json"
        if rj.exists() and a.split == "test":
            ref = json.load(open(rj))["test_dice"]
            got = np.mean([r["dice"] for r in res[v]])
            checks.append(f"  {v}: result.json test_dice {ref:.4f} | recalculado {got:.4f}"
                          + ("   <-- NÃO BATE: checkpoint não é o que gerou o result.json?" if abs(ref - got) > 2e-3 else "  ok"))
        if a.tta:
            print(f"{v}: predizendo com TTA...")
            Pt = predict(model, loader, dev, tta=True)
            res[v + "+tta"] = [metrics((Pt[i] > 127).astype(np.uint8), Y[i]) for i in range(len(X))]
        del model; torch.cuda.empty_cache()

    if not res: raise SystemExit("nenhum checkpoint encontrado")
    keys = list(res)
    D = {kk: np.array([r["dice"] for r in res[kk]]) for kk in keys}
    base = [kk for kk in keys if "+" not in kk]

    # --- CSV por imagem
    fkeys = list(feats[0])
    mkeys = ["dice", "iou", "hd95", "fp_rel", "fn_rel", "err_near_contour", "n_comp"]
    with open(out / "per_image.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image"] + fkeys + [f"{kk}_{m}" for kk in keys for m in mkeys])
        for i in range(len(X)):
            wr.writerow([names[i]] + [feats[i][f] for f in fkeys] + [res[kk][i][m] for kk in keys for m in mkeys])

    L = []
    def p(s=""): L.append(s); print(s)

    p(f"=== {a.split}{a.tag} | seed {a.seed} | {len(X)} imagens ===\n")
    if checks:
        p("Conferência com result.json:"); [p(c) for c in checks]; p()
    p("Média por variante:")
    for kk in keys:
        r = res[kk]
        p(f"  {kk:14s} dice {D[kk].mean():.4f} (mediana {np.median(D[kk]):.4f}) | "
          f"iou {np.mean([x['iou'] for x in r]):.4f} | hd95 mediana {np.median([x['hd95'] for x in r]):6.2f}px | "
          f"imagens com >1 componente {np.mean([x['n_comp'] > 1 for x in r]) * 100:4.1f}%")

    p("\nDice por limiar (DIAGNÓSTICO: escolha o limiar na validação, nunca no teste):")
    for kk, sw in sweep.items():
        p(f"  {kk:14s} " + " | ".join(f"thr {t}: {d:.4f}" for t, d in sw.items()))
    p("  -> se o melhor limiar for < 0.5, parte da sub-segmentação é só calibração.")

    p("\nDistribuição do Dice (quantas imagens em cada faixa):")
    edges = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
    p("  " + " " * 14 + "".join(f"{f'[{edges[j]:.2f},{min(edges[j + 1], 1):.2f})':>13s}" for j in range(len(edges) - 1)))
    for kk in keys:
        h = np.histogram(D[kk], edges)[0]
        p(f"  {kk:14s}" + "".join(f"{c:13d}" for c in h))
    p("  -> se poucas imagens muito ruins dominam a perda de média, o problema é robustez, não refinamento.")

    p(f"\nTipos de falha (dice < {a.bad}):")
    for kk in base:
        types = [failure_type(r, a.bad) for r in res[kk]]
        cnt = {t: types.count(t) for t in sorted(set(types)) if t != "ok"}
        lost = {t: sum(1 - res[kk][i]["dice"] for i in range(len(X)) if types[i] == t) / len(X) for t in cnt}
        p(f"  {kk}: " + "; ".join(f"{t}: {n} img (custa {lost[t] * 100:.2f} pp de dice médio)" for t, n in cnt.items()))

    p("\nDice médio por faixa de característica (Q1 = menor quartil):")
    for f in fkeys:
        vals = np.array([x[f] for x in feats], float)
        if f in ("touches_border",):
            groups = [("não", vals == 0), ("sim", vals == 1)]
        elif f == "gt_components":
            groups = [("1", vals <= 1), (">1", vals > 1)]
        else:
            q = np.nanquantile(vals, [0.25, 0.5, 0.75])
            b = np.digitize(vals, q)
            groups = [(f"Q{j + 1}≤{np.nanquantile(vals, (j + 1) / 4):.3g}", (b == j) & ~np.isnan(vals)) for j in range(4)]
        p(f"  {f}  (spearman c/ dice: " + ", ".join(f"{kk} {spearman(vals, D[kk]):+.2f}" for kk in base) + ")")
        for lbl, msk in groups:
            if msk.sum() == 0: continue
            p(f"    {lbl:16s} n={msk.sum():4d} | " + " | ".join(f"{kk} {D[kk][msk].mean():.4f}" for kk in base))

    p("\nComparações pareadas (média da diferença de dice por imagem, IC 95% bootstrap):")
    p("  (atenção: o IC só cobre a variação do conjunto de teste, NÃO a variação entre seeds de treino)")
    ref = "unet" if "unet" in base else base[0]
    for kk in keys:
        if kk == ref: continue
        other = kk.split("+")[0] if "+" in kk else ref
        d = D[kk] - D[other]
        m, lo, hi = bootstrap_diff(d)
        p(f"  {kk:14s} - {other:9s}: {m * 100:+.2f} pp [{lo * 100:+.2f}, {hi * 100:+.2f}] | "
          f"melhor em {np.mean(d > 0) * 100:.0f}% das imagens")

    if kan_lines:
        p("\nCobertura do grid das KANLinear (entrada após LayerNorm):")
        for s in kan_lines: p(s)
        p("  -> fora da faixa central as bases B-spline não somam 1; fora da faixa estendida a spline vale 0.")

    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    for kk in base:
        idx = np.argsort(D[kk])[:a.worst]
        cv2.imwrite(str(out / f"worst_{kk}.png"), mosaic(X, Y, preds[kk], D[kk], names, idx))
    print(f"\nsalvo em {out}/")


if __name__ == "__main__":
    main()