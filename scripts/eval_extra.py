"""
Avaliação sem treino: limiar escolhido na validação (grade de train.THRS) e ensembles fixos, com e sem TTA.

Para cada run (<prefixo>_s<seed>, com best.pt e config.json), as probabilidades de validação e teste, com e
sem TTA diedral (8 transformações), ficam em cache (uint8, 0-255) em <cache>/<run>/{val,test}[_tta].npy e
são recalculadas só se o checkpoint for mais novo que o cache.

  - modelo único: em cada seed, o limiar é escolhido na validação (maior dice médio por imagem) e aplicado
    ao teste; a tabela mostra média ± desvio entre os seeds;
  - ensemble: média das probabilidades de todos os seeds dos prefixos listados; o limiar é escolhido na
    validação do próprio ensemble. Os membros são fixos (sem seleção gulosa: a validação tem 100 imagens).
Nada é escolhido olhando o teste.

Uso (da raiz do projeto):
    python -m scripts.eval_extra                                  # runs e ensembles E1/E2/E3 padrão
    python -m scripts.eval_extra --model "A=experiments/run_x/wunet_a" --ensemble "EA=experiments/run_x/wunet_a"
    python -m scripts.eval_extra --ensemble "E=experiments/run_x/wunet_a,experiments/run_y/unet_b"
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from dataset import make_dataset
from model import build_model
from train import THRS
from scripts.analyze import predict
from scripts.analyze_exps import global_metrics

R18, R18U, DWT = ("experiments/run_encoder/wunet_r18", "experiments/run_encoder/unet_r18",
                  "experiments/run_encdwt/wunet_r18_dwtiwt")
RUNS = [f"R18+IWT={R18}", f"R18 sem wavelet={R18U}",
        "R18 sem pré-treino=experiments/run_encoder/wunet_r18rand", f"R18+DWT+IWT={DWT}"] + \
       [f"W-UNet {w}=experiments/run_wave_bs32/wunet_{w}" for w in ("db4", "sym4", "db2", "bior4.4", "haar")]
ENSEMBLES = [f"E1={R18}", f"E2={R18},{R18U}", f"E3={R18},{R18U},{DWT}"]
EPS = 1e-6


def run_dirs(prefix, seeds):
    out = [Path(f"{prefix}_s{s}") for s in seeds]
    miss = [str(d) for d in out if not (d / "best.pt").exists()]
    if miss: print(f"[aviso] sem best.pt: {', '.join(miss)}")
    return [d for d in out if (d / "best.pt").exists()]


def probs(run, split, tta, a, cache={}):
    """Probabilidades uint8 (N,H,W) do run no split, do cache em disco ou calculadas (e salvas)."""
    f = Path(a.cache) / str(run).replace("/", "__") / f"{split}{'_tta' if tta else ''}.npy"
    ck = run / "best.pt"
    if f.exists() and f.stat().st_mtime >= ck.stat().st_mtime:
        return np.load(f)
    if cache.get("run") != run:                                   # carrega o modelo uma vez por run
        cfg = json.load(open(run / "config.json"))
        m = build_model(cfg).cuda().eval()
        m.load_state_dict(torch.load(ck, map_location="cuda", weights_only=True))
        cache.update(run=run, model=m, cfg=cfg)
    print(f"  predizendo {run} {split}{' +TTA' if tta else ''}", flush=True)
    ld = DataLoader(make_dataset(cache["cfg"], split), a.bs, shuffle=False, num_workers=2)
    P = predict(cache["model"], ld, "cuda", tta)
    f.parent.mkdir(parents=True, exist_ok=True); np.save(f, P)
    return P


def scores(P, Y, t):
    """Métricas no limiar t (P em escala 0-255): dice/iou médios por imagem e globais, em %."""
    B = P > t * 255
    tp = (B & Y).sum((1, 2)).astype(np.float64); ps, gs = B.sum((1, 2)), Y.sum((1, 2))
    g = global_metrics(B, Y)
    return dict(dice=100 * ((2 * tp + EPS) / (ps + gs + EPS)).mean(),
                iou=100 * ((tp + EPS) / (ps + gs - tp + EPS)).mean(),
                giou=g["iou"], dsc=g["dsc"], acc=g["acc"], se=g["se"], sp=g["sp"])


def pick(Pv, Yv):
    """Limiar com o maior dice médio por imagem na validação (empate: o menor, como no train.py)."""
    d = {t: scores(Pv, Yv, t)["dice"] for t in THRS}
    t = max(THRS, key=lambda k: d[k])
    return t, d[t]


def evaluate(Pv, Pt, Y):
    t, vd = pick(Pv, Y["val"])
    r = scores(Pt, Y["test"], t); r05 = scores(Pt, Y["test"], 0.5)
    return dict(thr=t, val=vd, **r, iou05=r05["giou"], dsc05=r05["dsc"], dice05=r05["dice"])


def fmt(v, d=2):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", action="append", help='"rótulo=prefixo" (repita); padrão: runs existentes')
    a.add_argument("--ensemble", action="append", help='"rótulo=prefixo1,prefixo2,..." (repita); padrão: E1/E2/E3')
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--data", default="data", help="máscaras de referência (sempre 256x256)")
    a.add_argument("--cache", default="experiments/cache_probs")
    a.add_argument("--out", default="experiments/eval_extra")
    a.add_argument("--no-tta", action="store_true"); a.add_argument("--bs", type=int, default=16)
    a = a.parse_args()
    models = [m.split("=", 1) for m in (a.model if a.model is not None else RUNS)]
    ens = [(l, p.split(",")) for l, p in (e.split("=", 1) for e in (a.ensemble if a.ensemble is not None else ENSEMBLES))]
    ttas = [False] if a.no_tta else [False, True]
    Y = {s: np.load(f"{a.data}/{s}.npz")["y"].astype(bool) for s in ("val", "test")}
    print(f"grade de limiar (validação): {THRS}")

    rows, checks = [], []
    for label, prefix in models:
        runs = run_dirs(prefix, a.seeds)
        for tta in ttas:
            rs = [evaluate(probs(r, "val", tta, a), probs(r, "test", tta, a), Y) for r in runs]
            if not rs: continue
            rows.append(dict(name=label, kind="modelo", tta=tta, n=len(rs), runs=[str(r) for r in runs], per_seed=rs))
            if not tta:                                            # confere com o result.json (limiar 0,5)
                for r, x in zip(runs, rs):
                    j = json.load(open(r / "result.json"))
                    ok = abs(j["test_dice"] * 100 - x["dice05"]) <= 0.2
                    checks.append(f"  {r}: result.json {j['test_dice'] * 100:.2f} | recalculado {x['dice05']:.2f}"
                                  + ("  ok" if ok else "   <-- NÃO BATE"))
    for label, prefixes in ens:
        runs = [r for p in prefixes for r in run_dirs(p, a.seeds)]
        if not runs: continue
        for tta in ttas:
            Pv = np.mean([probs(r, "val", tta, a).astype(np.float32) for r in runs], 0)
            Pt = sum(probs(r, "test", tta, a).astype(np.float32) for r in runs) / len(runs)
            rows.append(dict(name=label, kind="ensemble", tta=tta, n=len(runs), runs=[str(r) for r in runs],
                             per_seed=[evaluate(Pv, Pt, Y)]))

    L = []
    def p(s=""): L.append(s); print(s)
    p("# Avaliação sem treino: limiar escolhido na validação\n")
    p(f"Grade de limiar: {THRS[0]:.2f} a {THRS[-1]:.2f}, passo 0,05. Teste: {len(Y['test'])} imagens; validação: "
      f"{len(Y['val'])}. Modelo único: média ± desvio entre os seeds, cada seed com o seu limiar. Ensemble: média "
      "das probabilidades de todos os membros, limiar escolhido na validação do ensemble.\n")
    p("Dice e IoU médios por imagem; IoU, DSC, SE e SP globais (somando os pixels do teste). As duas últimas "
      "colunas são as métricas globais no limiar 0,5, para comparar com o MambaLiteUNet.\n")
    p("| modelo | tipo | TTA | n | limiar (val) | dice val | dice teste | IoU teste | IoU global | DSC global | SE | SP | IoU global 0,5 | DSC global 0,5 |")
    p("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        x = r["per_seed"]; g = lambda k: [s[k] for s in x]
        thr = "/".join(f"{t:.2f}" for t in g("thr"))
        p(f"| {r['name']} | {r['kind']} | {'sim' if r['tta'] else 'não'} | {r['n']} | {thr} | {fmt(g('val'))} | "
          f"{fmt(g('dice'))} | {fmt(g('iou'))} | {fmt(g('giou'))} | {fmt(g('dsc'))} | {fmt(g('se'))} | {fmt(g('sp'))} | "
          f"{fmt(g('iou05'))} | {fmt(g('dsc05'))} |")
    if checks:
        p("\nConferência com o result.json (sem TTA, limiar 0,5):"); [p(c) for c in checks]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(rows, open(out / "results.json", "w"), indent=1)
    print(f"\nsalvo em {out}/summary.md e results.json")


if __name__ == "__main__":
    main()
