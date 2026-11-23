import argparse, json, random, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import ISICDataset
from model import WKANUNet

VARIANTS = {"unet": (False, False), "kanunet": (False, True),
            "wunet": (True, False), "wkanunet": (True, True)}   # (use_wavelet, use_kan)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def seg_loss(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()

@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); D, I = [], []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        p = (torch.sigmoid(model(x)) > 0.5).float()
        inter = (p * y).sum((1, 2, 3)); tot = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        D.append((2 * inter + 1e-6) / (tot + 1e-6))
        I.append((inter + 1e-6) / (tot - inter + 1e-6))
    return torch.cat(D).mean().item(), torch.cat(I).mean().item()

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--variant", default="wkanunet", choices=VARIANTS)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--epochs", type=int, default=150)
    a.add_argument("--bs", type=int, default=16); a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--C", type=int, default=32); a.add_argument("--patience", type=int, default=30)
    a.add_argument("--out", default="runs")
    a = a.parse_args()

    seed_all(a.seed)
    dev = "cuda"
    out = Path(a.out) / f"{a.variant}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)

    tr = DataLoader(ISICDataset(a.data, "train", True), a.bs, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    va = DataLoader(ISICDataset(a.data, "val", False), 32, num_workers=2)
    te = DataLoader(ISICDataset(a.data, "test", False), 32, num_workers=2)

    w, k = VARIANTS[a.variant]
    model = WKANUNet(3, 1, a.C, use_wavelet=w, use_kan=k).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{a.variant} | {n_params:.2f} M params")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)

    best, bad = -1, 0
    for ep in range(a.epochs):
        model.train(); t0, tot = time.time(), 0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = seg_loss(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        sched.step()
        vd, vi = evaluate(model, va, dev)
        print(f"ep {ep:3d} loss {tot/len(tr):.4f} val dice {vd:.4f} iou {vi:.4f} ({time.time()-t0:.0f}s)")
        if vd > best:
            best, bad = vd, 0; torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience: print("early stop"); break

    model.load_state_dict(torch.load(out / "best.pt"))
    td, ti = evaluate(model, te, dev)
    res = dict(variant=a.variant, seed=a.seed, params_M=n_params, val_dice=best, test_dice=td, test_iou=ti)
    json.dump(res, open(out / "result.json", "w")); print(res)

if __name__ == "__main__":
    main()