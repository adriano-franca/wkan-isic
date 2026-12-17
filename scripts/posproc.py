"""Limiar, TTA e ensemble sobre checkpoints já treinados (nenhum treino).

Limiar e configuração final são escolhidos SÓ na validação; o teste é apenas relatado.
  - TTA flip4: média das probabilidades em identidade, flip H, flip V e os dois
  - TTA d4:    as 8 simetrias do quadrado (flips + rotações de 90°)
  - ensemble:  média das probabilidades dos seeds
Uso (da raiz): python -m scripts.posproc --runs experiments/run_wave_bs32/wunet_db4_s{0,1,2} --out experiments/posproc
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader, Subset
from dataset import ISICDataset
from model import build_model

THRS = [round(0.30 + 0.05 * i, 2) for i in range(13)]          # 0.30 ... 0.90
TTAS = {"sem": [(0, False)], "flip4": [(0, False), (0, True), (2, False), (2, True)],
        "d4": [(k, f) for k in range(4) for f in (False, True)]}   # (nº de rot90, flip H)


@torch.no_grad()
def probs(model, loader):
    """{tta: probabilidades (N,H,W)} na CPU."""
    out = {t: [] for t in TTAS}
    for x, _ in loader:
        x, p = x.cuda(), {}
        for k, f in TTAS["d4"]:
            z = torch.rot90(x.flip(3) if f else x, k, (2, 3))
            q = torch.rot90(torch.sigmoid(model(z)), -k, (2, 3))
            p[k, f] = (q.flip(3) if f else q)[:, 0]
        for t, views in TTAS.items():
            out[t].append(torch.stack([p[v] for v in views]).mean(0).cpu())
    return {t: torch.cat(v) for t, v in out.items()}


def metrics(p, y, thr):
    tp = fp = fn = 0; D, I = [], []
    for a, b in zip(p.split(100), y.split(100)):
        a, b = (a.cuda() > thr), b.cuda() > 0.5
        t = (a & b).sum((1, 2)).double(); f = (a & ~b).sum((1, 2)).double(); n = (~a & b).sum((1, 2)).double()
        D.append((2 * t + 1e-6) / (2 * t + f + n + 1e-6)); I.append((t + 1e-6) / (t + f + n + 1e-6))
        tp += t.sum().item(); fp += f.sum().item(); fn += n.sum().item()
    return dict(dice=torch.cat(D).mean().item(), iou=torch.cat(I).mean().item(),
                iou_glob=tp / (tp + fp + fn), dsc_glob=2 * tp / (2 * tp + fp + fn))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", nargs="+", required=True); a.add_argument("--data", default="data")
    a.add_argument("--out", default="experiments/posproc"); a.add_argument("--limit", type=int, default=0)
    a = a.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    P, Y = {"val": [], "test": []}, {}
    for s in P:
        ds = ISICDataset(a.data, s, False)
        if a.limit: ds = Subset(ds, range(a.limit))
        dl = DataLoader(ds, 16, num_workers=2)
        Y[s] = torch.cat([y[:, 0] for _, y in dl])
        for r in a.runs:
            m = build_model(json.load(open(f"{r}/config.json"))).cuda().eval()
            m.load_state_dict(torch.load(f"{r}/best.pt", weights_only=True))
            P[s].append(probs(m, dl))
    if not a.limit:                                              # confere com o que o train.py registrou
        for i, r in enumerate(a.runs):
            ref = json.load(open(f"{r}/result.json")); got = metrics(P["test"][i]["sem"], Y["test"], 0.5)["dice"]
            print(f"conferência {r}: teste {100*got:.3f} | result.json {100*ref['test_dice']:.3f}")
            assert abs(got - ref["test_dice"]) < 5e-4, "não reproduz o result.json"

    rows = []
    for t in TTAS:
        groups = {"individual": [{s: P[s][i][t] for s in P} for i in range(len(a.runs))],
                  "ensemble": [{s: torch.stack([p[t] for p in P[s]]).mean(0) for s in P}]}
        for g, preds in groups.items():
            per = []
            for p in preds:
                curve = {h: metrics(p["val"], Y["val"], h)["dice"] for h in THRS}
                thr = max(THRS, key=curve.get)
                per.append(dict(thr=thr, curva_val=curve, **{f"{s}@{n}": metrics(p[s], Y[s], h)
                                for s in P for n, h in (("0.5", 0.5), ("val", thr))}))
            rows.append(dict(modelo=g, tta=t, runs=per))
    json.dump(dict(args=vars(a), linhas=rows), open(out / "posproc.json", "w"), indent=1)

    def fmt(r, c, k):
        v = [100 * x[c][k] for x in r["runs"]]
        return f"{np.mean(v):.2f}" + (f" ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else "")
    L = ["| modelo | TTA | limiar | val dice | test dice | test IoU | IoU global | DSC global |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for c in ("0.5", "val"):
            thr = "0.5" if c == "0.5" else "val: " + "/".join(str(x["thr"]) for x in r["runs"])
            L.append(f"| {r['modelo']} | {r['tta']} | {thr} | {fmt(r, 'val@'+c, 'dice')} | " +
                     " | ".join(fmt(r, "test@" + c, k) for k in ("dice", "iou", "iou_glob", "dsc_glob")) + " |")
    (out / "posproc.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    for g in ("individual", "ensemble"):
        b = max((r for r in rows if r["modelo"] == g), key=lambda r: np.mean([x["val@val"]["dice"] for x in r["runs"]]))
        print(f"escolhido pela validação ({g}): TTA {b['tta']}, limiar(es) {[x['thr'] for x in b['runs']]}")


if __name__ == "__main__":
    main()
