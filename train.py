import argparse, copy, json, random, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import ISICDataset
from model import VARIANTS, build_model

THRS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def seg_loss(logits, y, kind="bce_dice"):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    tp = (p * y).sum((1, 2, 3)); fp = (p * (1 - y)).sum((1, 2, 3)); fn = ((1 - p) * y).sum((1, 2, 3))
    if kind == "bce_dice":
        region = 1 - (2 * tp + 1) / (2 * tp + fp + fn + 1)           # idêntico ao Dice original
    else:                                                             # Tversky: FN pesa mais que FP
        region = 1 - (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)
    return bce + region.mean()

@torch.no_grad()
def evaluate(model, loader, dev, thrs=(0.5,)):
    """Dice/IoU médios por imagem para cada limiar. Retorna {thr: (dice, iou)}."""
    model.eval(); D = {t: [] for t in thrs}; I = {t: [] for t in thrs}
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        prob = torch.sigmoid(model(x))
        for t in thrs:
            p = (prob > t).float()
            inter = (p * y).sum((1, 2, 3)); tot = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
            D[t].append((2 * inter + 1e-6) / (tot + 1e-6))
            I[t].append((inter + 1e-6) / (tot - inter + 1e-6))
    return {t: (torch.cat(D[t]).mean().item(), torch.cat(I[t]).mean().item()) for t in thrs}

@torch.no_grad()
def ema_update(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)
    for e, b in zip(ema.buffers(), model.buffers()):          # BN running stats, grid
        e.copy_(b)

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--variant", default="wkanunet", choices=VARIANTS)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--epochs", type=int, default=150)
    a.add_argument("--bs", type=int, default=16); a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--C", type=int, default=32); a.add_argument("--patience", type=int, default=30)
    a.add_argument("--out", default="runs")
    a.add_argument("--tag", default="", help="sufixo do nome da pasta, p/ não sobrescrever runs anteriores")
    # ---- mudanças novas (defaults = baseline original)
    a.add_argument("--grid-range", type=float, default=1.0, help="grid da KAN em [-g, g]")
    a.add_argument("--grid-size", type=int, default=5)
    a.add_argument("--bn", action="store_true", help="BatchNorm nos ConvBlocks")
    a.add_argument("--attn", type=int, default=0, help="nº de blocos de self-attention no gargalo")
    a.add_argument("--wave", default="db4")
    a.add_argument("--loss", default="bce_dice", choices=["bce_dice", "bce_tversky"])
    a.add_argument("--ema", type=float, default=0.0, help="decay do EMA dos pesos (ex.: 0.999); 0 = desliga")
    a.add_argument("--color-constancy", action="store_true")
    a.add_argument("--strong-color", action="store_true")
    a.add_argument("--no-val", action="store_true",
                   help="retreino final: sem validação, treina todas as --epochs, usa os pesos finais e limiar 0.5")
    a = a.parse_args()

    seed_all(a.seed)
    dev = "cuda"
    out = Path(a.out) / f"{a.variant}{a.tag}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a).copy()
    json.dump(cfg, open(out / "config.json", "w"), indent=1)

    cc = a.color_constancy
    tr = DataLoader(ISICDataset(a.data, "train", True, cc, a.strong_color), a.bs, shuffle=True,
                    num_workers=8, pin_memory=True, drop_last=True)
    va = None if a.no_val else DataLoader(ISICDataset(a.data, "val", False, cc), 32, num_workers=2)
    te =DataLoader(ISICDataset(a.data, "test", False, cc), 32, num_workers=2)

    model = build_model(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{a.variant}{a.tag} | {n_params:.2f} M params")

    ema = None
    if a.ema > 0:
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters(): p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)

    best, bad, step = -1, 0, 0
    for ep in range(a.epochs):
        model.train(); t0, tot = time.time(), 0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = seg_loss(model(x), y, a.loss)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item(); step += 1
            if ema is not None:
                ema_update(ema, model, min(a.ema, (1 + step) / (10 + step)))   # warm-up do decay
        sched.step()
        ev = ema if ema is not None else model
        if a.no_val:                       # nada é escolhido durante o treino: segue até a última época
            print(f"ep {ep:3d} loss {tot/len(tr):.4f} ({time.time()-t0:.0f}s)")
            continue
        vd, vi = evaluate(ev, va, dev)[0.5]
        print(f"ep {ep:3d} loss {tot/len(tr):.4f} val dice {vd:.4f} iou {vi:.4f} ({time.time()-t0:.0f}s)")
        if vd > best:
            best, bad = vd, 0; torch.save(ev.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience: print("early stop"); break

    ev = ema if ema is not None else model
    if a.no_val:                           # pesos da última época (EMA, se ligado), limiar fixo 0.5
        torch.save(ev.state_dict(), out / "final.pt")
        test = evaluate(ev, te, dev)
        res = dict(variant=a.variant, tag=a.tag, seed=a.seed, params_M=n_params, val_dice=None,
                   test_dice=test[0.5][0], test_iou=test[0.5][1], thr=0.5,
                   test_dice_thr=test[0.5][0], test_iou_thr=test[0.5][1], epochs_trained=a.epochs)
        json.dump(res, open(out / "result.json", "w")); print(res)
        return
    ev.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    # limiar escolhido NA VALIDAÇÃO e só depois aplicado ao teste (nunca escolher no teste)
    val = evaluate(ev, va, dev, THRS)
    thr = max(THRS, key=lambda t: val[t][0])
    test = evaluate(ev, te, dev, sorted({0.5, thr}))
    res = dict(variant=a.variant, tag=a.tag, seed=a.seed, params_M=n_params, val_dice=best,
               test_dice=test[0.5][0], test_iou=test[0.5][1],
               thr=thr, test_dice_thr=test[thr][0], test_iou_thr=test[thr][1])
    json.dump(res, open(out / "result.json", "w")); print(res)

if __name__ == "__main__":
    main()