import argparse, copy, json, random, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import ISICDataset, ISICDatasetMLU, data_dir
from model import VARIANTS, build_model

THRS = [round(0.30 + 0.05 * i, 2) for i in range(11)]     # 0.30 .. 0.80 (até o run_encdwt: 0.30 .. 0.60)

def to_mask_size(logits, y):
    """Logits na resolução da máscara (bilinear), antes do limiar. Só age se as resoluções forem diferentes
    (ex.: entrada 384 avaliada contra as máscaras de 256)."""
    if logits.shape[-2:] != y.shape[-2:]:
        logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
    return logits

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def edge(p, k):
    """Borda suave (gradiente morfológico): dilatação - erosão, com max-pooling k x k e stride 1."""
    return F.max_pool2d(p, k, 1, k // 2) + F.max_pool2d(-p, k, 1, k // 2)

def contour_loss(logits, y, k=5):
    """1 - Dice(edge(p), edge(y)) por imagem. Simétrico: penaliza a borda deslocada para fora e para dentro."""
    pe, ye = edge(torch.sigmoid(logits), k), edge(y, k)
    inter = (pe * ye).sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (pe.sum((1, 2, 3)) + ye.sum((1, 2, 3)) + 1)).mean()

def ds_loss(out, y, kind="bce_dice", ds_weights=(0.4, 0.2, 0.1), contour_w=0.0, contour_k=5):
    """Loss do treino: seg_loss na saída principal; com supervisão profunda (out = [main, aux_H2, aux_H4,
    aux_H8]) soma w_k * seg_loss dos logits auxiliares ampliados (bilinear) para o tamanho de y.
    contour_w > 0 soma contour_w * contour_loss, só na saída principal."""
    main, aux = (out[0], out[1:]) if isinstance(out, list) else (out, [])
    up = lambda z: F.interpolate(z, size=y.shape[-2:], mode="bilinear", align_corners=False)
    loss = seg_loss(main, y, kind) + sum(w * seg_loss(up(z), y, kind) for w, z in zip(ds_weights, aux))
    if contour_w > 0:
        loss = loss + contour_w * contour_loss(main, y, contour_k)
    return loss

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
        prob = torch.sigmoid(to_mask_size(model(x), y))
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
    a.add_argument("--bs", type=int, default=32); a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--C", type=int, default=32); a.add_argument("--patience", type=int, default=30)
    a.add_argument("--out", default="runs")
    a.add_argument("--tag", default="", help="sufixo do nome da pasta, p/ não sobrescrever runs anteriores")
    # ---- mudanças novas (defaults = baseline original)
    a.add_argument("--grid-range", type=float, default=1.0, help="grid da KAN em [-g, g]")
    a.add_argument("--grid-size", type=int, default=5)
    a.add_argument("--bn", action="store_true", help="BatchNorm nos ConvBlocks")
    a.add_argument("--attn", type=int, default=0, help="nº de blocos de self-attention no gargalo")
    a.add_argument("--cga", action="store_true", help="Cross-Gated Attention (sem Mamba) nos skips H/8, H/4, H/2")
    a.add_argument("--attn-gates", action="store_true", help="attention gates (Attention U-Net) nos skips H/8, H/4, H/2")
    a.add_argument("--rev-attn", action="store_true",
                   help="atenção reversa (PraNet) no decoder; os mapas de H/2, H/4 e H/8 entram na loss com --ds-weights")
    a.add_argument("--pad-reflect", action="store_true",
                   help="padding por reflexão de 32 px na entrada (256 -> 320) e saída recortada de volta para 256")
    a.add_argument("--strong-crop", action="store_true",
                   help="Affine de treino mais forte: escala 0,6-1,4 e translação de até 20%% (tira parte da lesão do quadro)")
    a.add_argument("--wave", default="db4")
    a.add_argument("--encoder", default="conv",
                   help="conv = encoder do artigo; resnet18 / resnet34 = ResNet (ImageNet) até o layer3; "
                        "timm:<nome> = encoder do timm (ex.: timm:efficientnet_b3), strides 2-16 + 1x1")
    a.add_argument("--no-pretrained", action="store_true", help="encoder pré-treinado com inicialização aleatória (controle)")
    a.add_argument("--enc-dwt", action="store_true", help="resnet18/34: soma os detalhes da DWT às 4 descidas")
    a.add_argument("--dec-iwt", action="store_true", help="IWT também nas subidas dec3, dec2 e dec1")
    a.add_argument("--img-size", type=int, default=256,
                   help="resolução de entrada; != 256 lê <data>_<size> (scripts/preprocess.py --size) e avalia nas máscaras de 256")
    a.add_argument("--deep-sup", action="store_true", help="supervisão profunda: cabeças auxiliares em H/8, H/4 e H/2")
    a.add_argument("--ds-guide", action="store_true", help="com --deep-sup: a máscara auxiliar de cada nível entra no seguinte")
    a.add_argument("--ds-weights", default="0.4,0.2,0.1", help="pesos das perdas auxiliares H/2, H/4, H/8")
    a.add_argument("--contour-w", type=float, default=0.0, help="peso da loss de contorno simétrica (0 = desligada)")
    a.add_argument("--contour-k", type=int, default=5, help="tamanho (ímpar) do max-pooling da borda suave")
    a.add_argument("--loss", default="bce_dice", choices=["bce_dice", "bce_tversky"])
    a.add_argument("--ema", type=float, default=0.0, help="decay do EMA dos pesos (ex.: 0.999); 0 = desliga")
    a.add_argument("--color-constancy", action="store_true")
    a.add_argument("--lab-enc1", action="store_true", help="enc1 recebe RGB + Lab (6 canais); o backbone só o RGB")
    a.add_argument("--clahe-aug", action="store_true", help="A.CLAHE(clip_limit=2.0, p=0.3) nas augmentations de treino")
    a.add_argument("--strong-color", action="store_true")
    a.add_argument("--no-val", action="store_true",
                   help="retreino final: sem validação, treina todas as --epochs, usa os pesos finais e limiar 0.5")
    a.add_argument("--protocol", default="ours", choices=["ours", "mlu"],
                   help="mlu = receita/avaliação idênticas ao MambaLiteUNet (ver train_mlu)")
    a = a.parse_args()
    assert a.encoder in ("conv", "resnet18", "resnet34") or a.encoder.startswith("timm:"), a.encoder
    assert not a.ds_guide or a.deep_sup, "--ds-guide exige --deep-sup"
    a.ds_weights = [float(w) for w in a.ds_weights.split(",")]
    assert len(a.ds_weights) == 3, "--ds-weights: três pesos (H/2, H/4, H/8)"
    assert a.contour_k % 2 == 1, "--contour-k precisa ser ímpar"
    assert not (a.rev_attn and a.deep_sup), "--rev-attn já tem supervisão profunda própria"
    assert not (a.attn_gates and a.cga), "--attn-gates e --cga usam os mesmos skips"
    if a.protocol == "mlu":
        assert a.img_size == 256, "--protocol mlu só em 256"
        assert not (a.deep_sup or a.rev_attn), "--deep-sup/--rev-attn não são suportados com --protocol mlu"
        assert a.contour_w == 0, "--contour-w não é suportado com --protocol mlu"
        assert not (a.lab_enc1 or a.clahe_aug), "--lab-enc1/--clahe-aug não são suportados com --protocol mlu"
        assert not (a.pad_reflect or a.strong_crop), "--pad-reflect/--strong-crop não são suportados com --protocol mlu"
        return train_mlu(a)

    seed_all(a.seed)
    dev = "cuda"
    out = Path(a.out) / f"{a.variant}{a.tag}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a).copy()
    json.dump(cfg, open(out / "config.json", "w"), indent=1)

    cc, root = a.color_constancy, data_dir(cfg)
    tr = DataLoader(ISICDataset(root, "train", True, cc, a.strong_color, a.lab_enc1, a.clahe_aug, a.strong_crop), a.bs,
                    shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    va = None if a.no_val else DataLoader(ISICDataset(root, "val", False, cc, lab=a.lab_enc1), 32, num_workers=2)
    te =DataLoader(ISICDataset(root, "test", False, cc, lab=a.lab_enc1), 32, num_workers=2)

    model = build_model(cfg, init=True).to(dev)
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
            loss = ds_loss(model(x), y, a.loss, a.ds_weights, a.contour_w, a.contour_k)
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

@torch.no_grad()
def global_metrics(model, loader, dev, thr=0.5):
    """Igual ao engine.py do MambaLiteUNet/VM-UNet: matriz de confusão somando TODOS os pixels do
    teste (pred >= thr, gt >= 0.5), a 256x256. Também devolve Dice/IoU médios por imagem."""
    model.eval(); TP = FP = FN = TN = 0; D, I = [], []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        p = (torch.sigmoid(to_mask_size(model(x), y)) >= thr).float(); g = (y >= 0.5).float()
        tp = (p * g).sum((1, 2, 3)); fp = (p * (1 - g)).sum((1, 2, 3)); fn = ((1 - p) * g).sum((1, 2, 3))
        TP += tp.sum().item(); FP += fp.sum().item(); FN += fn.sum().item()
        TN += ((1 - p) * (1 - g)).sum().item()
        D.append((2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)); I.append((tp + 1e-6) / (tp + fp + fn + 1e-6))
    return dict(iou=TP / (TP + FP + FN), dsc=2 * TP / (2 * TP + FP + FN), acc=(TP + TN) / (TP + TN + FP + FN),
                sp=TN / (TN + FP), se=TP / (TP + FN),
                dice_img=torch.cat(D).mean().item(), iou_img=torch.cat(I).mean().item())

def train_mlu(a):
    """Receita do MambaLiteUNet (configs/config_setting.py, train.py, engine.py):
    300 épocas, batch 8, AdamW(lr 1e-3, betas (0.9, 0.999), wd 1e-2), CosineAnnealingLR(T_max=50,
    eta_min=1e-5) com step por época, BCE+Dice, sem grad clip, sem early stopping. A cada época
    calcula a loss média na validação (batch 1) e guarda o checkpoint de MENOR loss de validação;
    no fim avalia esse checkpoint no teste com métricas globais e limiar 0.5."""
    seed_all(a.seed); dev = "cuda"
    out = Path(a.out) / f"{a.variant}{a.tag}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a).copy(); cfg.update(epochs=300, bs=8, lr=1e-3, wd=1e-2, T_max=50, eta_min=1e-5)
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    winit = lambda w: np.random.seed((torch.initial_seed() + w) % 2**32)
    tr = DataLoader(ISICDatasetMLU(a.data, "train", True), 8, shuffle=True, num_workers=8,
                    pin_memory=True, worker_init_fn=winit)
    va = DataLoader(ISICDatasetMLU(a.data, "val", False), 1, num_workers=2)
    te = DataLoader(ISICDatasetMLU(a.data, "test", False), 16, num_workers=2)
    model = build_model(cfg, init=True).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{a.variant}{a.tag} [protocolo mlu] | {n_params:.2f} M params")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
    best, best_ep = float("inf"), -1
    for ep in range(300):
        model.train(); t0, tot = time.time(), 0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = seg_loss(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        model.eval(); vl = 0
        with torch.no_grad():
            for x, y in va:
                vl += seg_loss(model(x.to(dev)), y.to(dev)).item()
        vl /= len(va)
        print(f"ep {ep:3d} loss {tot/len(tr):.4f} val loss {vl:.4f} lr {opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)")
        if vl < best:
            best, best_ep = vl, ep; torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    m = global_metrics(model, te, dev)
    res = dict(variant=a.variant, tag=a.tag, seed=a.seed, params_M=n_params, protocol="mlu",
               val_loss=best, best_epoch=best_ep, **{f"test_{k}": v for k, v in m.items()})
    json.dump(res, open(out / "result.json", "w")); print(res)

if __name__ == "__main__":
    main()