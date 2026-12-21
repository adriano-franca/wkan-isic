"""Diagramas SVG das redes da ablação (encoder convolucional e encoder ResNet-18).

Uso: python scripts/draw_arch.py [--out figuras/arquiteturas]
Gera um SVG por rede. A estrutura segue model.py (C = 32, entrada 3x256x256).
"""
import argparse
from html import escape
from pathlib import Path

# cores por tipo de operação
COL = {
    "conv": ("#dbe7f5", "#3d6ea8"),     # convoluções comuns
    "pool": ("#eeeeee", "#777777"),     # pooling / concat / norm
    "wave": ("#d8f0dc", "#2e7d3a"),     # DWT / IWT
    "kan":  ("#e9dcf5", "#6a3d9a"),     # bloco KAN
    "mlp":  ("#fde9d4", "#b8651b"),     # bloco MLP (ConvMix, mesmo nº de parâmetros da KAN)
    "res":  ("#fbe0e0", "#b03a3a"),     # ResNet-18 pré-treinada
    "att":  ("#fff4c2", "#9a7400"),     # atenção (attention gate / atenção reversa)
    "io":   ("#ffffff", "#333333"),
}
FONT = "font-family='Helvetica, Arial, sans-serif'"
W, LEVEL_Y0, LEVEL_DY, BOX_H = 1180, 178, 118, 84
ENC_X, DEC_X, BOX_W = 40, 700, 440
BOT_X = (W - BOX_W) // 2
RES = [256, 128, 64, 32, 16]


def chip_w(t):
    return 14 + 6.9 * len(t)


class SVG:
    def __init__(self):
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, t, size=13, anchor="start", weight="normal", color="#222", italic=False):
        st = " font-style='italic'" if italic else ""
        self.add(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' "
                 f"font-weight='{weight}' fill='{color}' {FONT}{st}>{escape(t)}</text>")

    def rect(self, x, y, w, h, fill, stroke, rx=8, dash=False, sw=1.4):
        d = " stroke-dasharray='6 4'" if dash else ""
        self.add(f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' rx='{rx}' "
                 f"fill='{fill}' stroke='{stroke}' stroke-width='{sw}'{d}/>")

    def path(self, d, color="#444", dash=False, sw=1.6, arrow=True):
        da = " stroke-dasharray='5 4'" if dash else ""
        mk = " marker-end='url(#arr)'" if arrow else ""
        self.add(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{sw}'{da}{mk}/>")

    def chips(self, x, y, items, maxw):
        """items = [(texto, tipo)]; quebra a linha quando passa de maxw. Devolve a altura usada."""
        cx, cy = x, y
        for t, kind in items:
            w = chip_w(t)
            if cx + w > x + maxw and cx > x:
                cx, cy = x, cy + 26
            f, s = COL[kind]
            self.rect(cx, cy, w, 21, f, s, rx=5, sw=1.1)
            self.text(cx + w / 2, cy + 15, t, 11.5, "middle", color=s)
            cx += w + 6
        return cy + 21 - y

    def render(self, h):
        head = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{h}' viewBox='0 0 {W} {h}'>"
                "<defs><marker id='arr' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
                "orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='#444'/></marker></defs>"
                f"<rect width='{W}' height='{h}' fill='white'/>")
        return head + "".join(self.parts) + "</svg>\n"


def block(svg, x, y, title, dims, items, kind="conv", group=None):
    f, s = COL[kind]
    svg.rect(x, y, BOX_W, BOX_H, "#fcfcfc" if kind != "res" else "#fff7f7", s)
    svg.text(x + 12, y + 20, title, 13.5, weight="bold", color=s)
    svg.text(x + BOX_W - 12, y + 20, dims, 12, "end", color="#555")
    svg.chips(x + 12, y + 30, items, BOX_W - 24)


def ly(level):
    return LEVEL_Y0 + level * LEVEL_DY


def draw(name, variant, encoder, params, desc, ag=False, ra=False):
    global W
    W = 1440 if ra else 1180
    wav = variant in ("wunet", "wkanunet")
    kan = variant in ("kanunet", "wkanunet")
    r18 = encoder == "resnet18"
    blk = ("bloco KAN", "kan") if kan else ("bloco MLP", "mlp")
    svg = SVG()
    svg.text(W / 2, 34, name, 22, "middle", "bold")
    svg.text(W / 2, 58, f"{desc} · {params} M parâmetros · entrada 3×256×256", 13.5, "middle", color="#444")
    svg.text(ENC_X + BOX_W / 2, 90, "Encoder", 15, "middle", "bold", "#333")
    svg.text(DEC_X + BOX_W / 2, 90, "Decoder", 15, "middle", "bold", "#333")

    # ---------------- encoder ----------------
    enc = []   # (título, dims, chips, kind)
    enc.append(("enc1 · ConvBlock", "32 × 256²", [("Conv 3×3", "conv"), ("ReLU", "pool"),
                                                  ("Conv 3×3", "conv"), ("ReLU", "pool")], "conv"))
    if r18:
        enc += [("ResNet-18 · conv1", "64 × 128²", [("Conv 7×7 s2", "res"), ("BN", "res"), ("ReLU", "res")], "res"),
                ("ResNet-18 · layer1", "64 × 64²", [("MaxPool 3×3 s2", "res"), ("2× BasicBlock", "res")], "res"),
                ("ResNet-18 · layer2", "128 × 32²", [("2× BasicBlock (1º com s2)", "res")], "res"),
                ("ResNet-18 · layer3", "256 × 16²", [("2× BasicBlock (1º com s2)", "res")], "res")]
    else:
        down = ([("Conv 3×3", "conv"), ("DWT db4 → 4 sub-bandas", "wave"), ("Conv 1×1", "conv"), ("LayerNorm", "pool")]
                if wav else [("Conv 3×3", "conv"), ("Conv 2×2 s2", "conv"), ("LayerNorm", "pool")])
        enc += [("enc2 · ConvBlock", "32 × 128²", [("AvgPool 2", "pool"), ("Conv 3×3", "conv"), ("ReLU", "pool"),
                                                   ("Conv 3×3", "conv"), ("ReLU", "pool")], "conv"),
                ("enc3 · ConvBlock", "64 × 64²", [("AvgPool 2", "pool"), ("Conv 3×3", "conv"), ("ReLU", "pool"),
                                                  ("Conv 3×3", "conv"), ("ReLU", "pool")], "conv"),
                ("down1", "128 × 32²", down + [("2× " + blk[0], blk[1])], "wave" if wav else "conv"),
                ("down2 (gargalo)", "256 × 16²", down + [("2× " + blk[0], blk[1])], "wave" if wav else "conv")]

    # posições: níveis 0-3 na coluna esquerda; nível 4 (gargalo) no centro
    pos = [(ENC_X, ly(i)) for i in range(4)] + [(BOT_X, ly(4))]
    for i, (t, d, items, k) in enumerate(enc):
        block(svg, *pos[i], t, d, items, k)

    # entrada (acima do enc1)
    in_x = ENC_X + BOX_W / 2
    svg.rect(in_x - 80, 106, 160, 34, COL["io"][0], COL["io"][1])
    svg.text(in_x, 128, "imagem RGB 3×256²", 12.5, "middle")
    svg.path(f"M{in_x},{140} L{in_x},{ly(0) - 3}")
    if r18:
        # a imagem também entra na ResNet (em paralelo ao enc1), pela esquerda
        xl = ENC_X - 26
        svg.path(f"M{in_x - 80},{123} L{xl},{123} L{xl},{ly(1) + 42} L{ENC_X - 3},{ly(1) + 42}")
        svg.rect(ENC_X - 14, ly(1) - 10, BOX_W + 28, ly(3) + BOX_H - ly(1) + 20, "none", COL["res"][1], rx=12, dash=True)
        svg.rect(BOT_X - 14, ly(4) - 10, BOX_W + 28, BOX_H + 20, "none", COL["res"][1], rx=12, dash=True)
        svg.text(ENC_X - 6, ly(1) - 16, "ResNet-18 pré-treinada na ImageNet (até o layer3)", 12, color=COL["res"][1],
                 weight="bold")

    # setas descendo no encoder
    first = 1 if r18 else 0
    for i in range(first, 3):
        svg.path(f"M{in_x},{ly(i) + BOX_H} L{in_x},{ly(i + 1) - 3}")
    svg.path(f"M{in_x},{ly(3) + BOX_H} L{in_x},{ly(4) + BOX_H / 2} L{BOT_X - 3},{ly(4) + BOX_H / 2}")

    # ---------------- decoder ----------------
    if wav:
        up = [("Conv 2×2 → 4 sub-bandas", "wave"), ("IWT db4", "wave")]
    else:
        up = [("ConvTranspose 2×2 s2", "conv")]
    c2 = 64 if r18 else 32
    g = [("attention gate no skip", "att")] if ag else []
    dec = [("up1", "128 × 32²", up + g + [("concat skip (128)", "pool"), ("Conv 1×1", "conv"), ("1× " + blk[0], blk[1])],
            "wave" if wav else "conv"),
           ("dec3 · UpBlock", "64 × 64²", [("ConvTranspose 2×2 s2", "conv")] + g + [("concat skip (64)", "pool"),
                                           ("ConvBlock", "conv")], "conv"),
           ("dec2 · UpBlock", "32 × 128²", [("ConvTranspose 2×2 s2", "conv")] + g + [(f"concat skip ({c2})", "pool"),
                                            ("ConvBlock", "conv")], "conv"),
           ("dec1 · UpBlock", "32 × 256²", [("ConvTranspose 2×2 s2", "conv"), ("concat skip (32)", "pool"),
                                            ("ConvBlock", "conv")], "conv")]
    for j, (t, d, items, k) in enumerate(dec):
        block(svg, DEC_X, ly(3 - j), t, d, items, k)
    out_x = DEC_X + BOX_W / 2
    svg.path(f"M{BOT_X + BOX_W},{ly(4) + BOX_H / 2} L{out_x},{ly(4) + BOX_H / 2} L{out_x},{ly(3) + BOX_H + 3}")
    for lv in (3, 2, 1):
        svg.path(f"M{out_x},{ly(lv)} L{out_x},{ly(lv - 1) + BOX_H + 3}")
    # cabeça (acima do dec1)
    if not ra:
        svg.rect(out_x - 175, 106, 350, 34, "#ffffff", "#333")
        svg.text(out_x, 128, "Conv 1×1 → logits 1×256² → sigmoide → máscara", 12, "middle")
        svg.path(f"M{out_x},{ly(0)} L{out_x},{143}")
    else:
        # coluna da atenção reversa: p8 (grosseiro) -> p4 -> p2 -> saída
        rx, rw, rh = DEC_X + BOX_W + 46, 230, 54
        fa, sa = COL["att"]
        svg.text(rx + rw / 2, 90, "Atenção reversa", 15, "middle", "bold", sa)
        names = [("p8 · 1×32² (mapa grosseiro)", "Conv 1×1 sobre a saída do up1"),
                 ("p4 · 1×64²", "up(p8) + R(dec3 · (1 − σ(up p8)))"),
                 ("p2 · 1×128²", "up(p4) + R(dec2 · (1 − σ(up p4)))"),
                 ("saída · 1×256²", "up(p2) + R(dec1 · (1 − σ(up p2)))")]
        for j, (t1, t2) in enumerate(names):
            lv = 3 - j
            yb = ly(lv) + (BOX_H - rh) / 2
            svg.rect(rx, yb, rw, rh, fa, sa)
            svg.text(rx + 10, yb + 21, t1, 12.5, weight="bold", color=sa)
            svg.text(rx + 10, yb + 40, t2, 11, color="#444")
            svg.path(f"M{DEC_X + BOX_W},{ly(lv) + BOX_H / 2} L{rx - 3},{ly(lv) + BOX_H / 2}", color=sa)
            if j:
                svg.path(f"M{rx + rw / 2},{ly(lv + 1) + (BOX_H - rh) / 2} L{rx + rw / 2},{yb + rh + 3}", color=sa)
                svg.text(rx + rw / 2 + 6, ly(lv) + BOX_H + 22, "up ×2", 10.5, color=sa,
                         italic=True)
        svg.text(rx + rw / 2, ly(4) + 30, "p2, p4 e p8 também entram na loss", 11.5, "middle", color=sa)
        svg.text(rx + rw / 2, ly(4) + 47, "(pesos 0,4 / 0,2 / 0,1; só no treino)", 11.5, "middle", color=sa)
        svg.rect(rx, 106, rw, 34, "#ffffff", "#333")
        svg.text(rx + rw / 2, 128, "sigmoide → máscara", 12, "middle")
        svg.path(f"M{rx + rw / 2},{ly(0) + (BOX_H - rh) / 2} L{rx + rw / 2},{143}")

    # skips
    skip_lab = ["32 × 256²", f"{c2} × 128²", "64 × 64²", "128 × 32²"]
    for lv in range(4):
        y = ly(lv) + BOX_H / 2
        x0 = ENC_X + BOX_W + (14 if r18 and lv > 0 else 0)
        svg.path(f"M{x0},{y} L{DEC_X - 3},{y}", color="#888", dash=True)
        svg.text((x0 + DEC_X) / 2, y - 6 - (14 if ag and lv else 0), "skip " + skip_lab[lv], 11, "middle", color="#666")
        if ag and lv:                                   # attention gate nos skips H/2, H/4 e H/8
            cx = (x0 + DEC_X) / 2
            fa, sa = COL["att"]
            svg.rect(cx - 19, y - 11, 38, 22, fa, sa, rx=11, sw=1.3)
            svg.text(cx, y + 4, "AG", 11.5, "middle", "bold", sa)

    # ---------------- detalhes dos blocos ----------------
    y0 = ly(4) + BOX_H + 40
    svg.add(f"<line x1='30' y1='{y0 - 16}' x2='{W - 30}' y2='{y0 - 16}' stroke='#ccc'/>")
    svg.text(40, y0 + 4, "Blocos usados nesta rede", 14, weight="bold")
    rows = [("ConvBlock", [("Conv 3×3", "conv"), ("ReLU", "pool"), ("Conv 3×3", "conv"), ("ReLU", "pool")])]
    if kan:
        rows.append(("bloco KAN (+ residual)", [("tokens B·HW×C", "pool"), ("LayerNorm", "pool"),
                                                ("KAN B-spline cúbica (grid 5, [−1, 1])", "kan"),
                                                ("DWConv 3×3", "conv"), ("LayerNorm", "pool")]))
    else:
        rows.append(("bloco MLP (+ residual)", [("DWConv 3×3", "conv"), ("Conv 1×1 C→h", "mlp"), ("GELU", "pool"),
                                                ("Conv 1×1 h→C", "mlp"),
                                                ("h escolhido p/ igualar os parâmetros do bloco KAN", "pool")]))
    if wav:
        if not r18:
            rows.append(("descida wavelet", [("Conv 3×3", "conv"), ("DWT db4 (LL, LH, HL, HH)", "wave"),
                                             ("concat 4C", "pool"), ("Conv 1×1 → C", "conv"), ("LayerNorm", "pool")]))
        rows.append(("subida IWT", [("Conv 2×2 → 4C", "wave"), ("divide em LL, LH, HL, HH", "pool"),
                                    ("IWT db4 (dobra a resolução)", "wave")]))
    else:
        if not r18:
            rows.append(("descida sem wavelet", [("Conv 3×3", "conv"), ("Conv 2×2 s2", "conv"), ("LayerNorm", "pool")]))
        rows.append(("subida sem wavelet", [("ConvTranspose 2×2 s2", "conv")]))
    if ag:
        rows.append(("attention gate (AG)", [("Conv 1×1 no skip", "conv"), ("Conv 1×1 no decoder", "conv"),
                                             ("soma + ReLU", "pool"), ("Conv 1×1 → 1 canal", "conv"),
                                             ("sigmoide → α", "att"), ("skip × α", "att")]))
    if ra:
        rows.append(("atenção reversa (R)", [("up(p anterior)", "pool"), ("1 − sigmoide", "att"),
                                             ("× feature do decoder", "att"), ("Conv 3×3 + ReLU", "conv"),
                                             ("Conv 1×1 → resíduo", "conv"), ("+ up(p anterior)", "pool")]))
    y = y0 + 20
    for lab, items in rows:
        svg.text(40, y + 15, lab, 12.5, weight="bold", color="#333")
        h = svg.chips(230, y, items, W - 270)
        y += h + 12

    # legenda
    y += 8
    x = 40
    for kind, lab in (("conv", "convolução"), ("wave", "wavelet (DWT/IWT)"), ("kan", "KAN"), ("mlp", "MLP"),
                      ("res", "ResNet-18 pré-treinada"), ("att", "atenção"), ("pool", "pooling / norma / concat")):
        if kind == "res" and not r18 or kind == "kan" and not kan or kind == "mlp" and kan \
                or kind == "wave" and not wav or kind == "att" and not (ag or ra):
            continue
        f, s = COL[kind]
        svg.rect(x, y, 16, 16, f, s, rx=3, sw=1.1)
        svg.text(x + 22, y + 13, lab, 12)
        x += 40 + 6.6 * len(lab)
    return svg.render(int(y + 34))


NETS = [  # arquivo, título, variante, encoder, descrição[, flags]
    ("1_unet", "U-Net", "unet", "conv", "sem wavelet, sem KAN"),
    ("2_kanunet", "KAN-UNet", "kanunet", "conv", "blocos KAN em down1, down2 e up1, sem wavelet"),
    ("3_wunet", "W-UNet", "wunet", "conv", "DWT/IWT db4, blocos MLP"),
    ("4_wkanunet", "WKAN-UNet", "wkanunet", "conv", "DWT/IWT db4 + KAN (rede do artigo)"),
    ("5_wkanunet_ag", "WKAN-UNet + attention gates", "wkanunet", "conv", "attention gates nos skips H/8, H/4, H/2",
     {"attn_gates": True}),
    ("6_wkanunet_ra", "WKAN-UNet + atenção reversa", "wkanunet", "conv", "atenção reversa no decoder",
     {"rev_attn": True}),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figuras/arquiteturas")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model import build_model
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f, title, v, e, desc, *fl in NETS:
        fl = fl[0] if fl else {}
        m = build_model({"variant": v, "encoder": e, **fl})
        p = f"{sum(q.numel() for q in m.parameters()) / 1e6:.2f}".replace(".", ",")
        svg = draw(title, v, e, p, desc, fl.get("attn_gates", False), fl.get("rev_attn", False))
        (out / f"{f}.svg").write_text(svg, encoding="utf-8")
        print(out / f"{f}.svg")
