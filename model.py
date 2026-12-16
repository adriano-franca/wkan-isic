import math
import torch, torch.nn as nn, torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse

WAVE, MODE = "db4", "periodization"   # 'periodization' mantém exatamente H/2 x W/2

# Todos os argumentos novos têm default = comportamento original, então checkpoints antigos
# continuam carregando e sanity.py / bench.py funcionam sem mudança.


class ConvBlock(nn.Sequential):            # Conv3x3-[BN]-ReLU-Conv3x3-[BN]-ReLU
    def __init__(self, cin, cout, bn=False):
        layers = []
        for a, b in ((cin, cout), (cout, cout)):
            layers.append(nn.Conv2d(a, b, 3, padding=1, bias=not bn))
            if bn:
                layers.append(nn.BatchNorm2d(b))
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)

USE_COMPILE = True    # compila só as bases B-spline; cai p/ eager sozinho se o compile falhar

def _bases(x, g, order: int, h: float):
    x = x.unsqueeze(-1)
    b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
    for k in range(1, order + 1):
        b = ((x - g[:, :-(k + 1)]) * b[:, :, :-1]
             + (g[:, k + 1:] - x) * b[:, :, 1:]) * (1.0 / (h * k))
    return b

def _bases_cubic(x, g0: float, n: int, h: float):
    # B-spline cúbica cardinal em forma fechada (grid uniforme): sem fatiamentos, backward barato.
    # Base j tem suporte [g_j, g_{j+4}]; r = |s - 2| com s = (x - g_0)/h - j.
    s = (x.unsqueeze(-1) - g0) / h - torch.arange(n, device=x.device, dtype=x.dtype)
    r = (s - 2).abs()
    inner = (4 - 6 * r * r + 3 * r * r * r) / 6
    outer = (2 - r).clamp(min=0) ** 3 / 6
    return torch.where(r < 1, inner, outer)

_cubic_compiled = torch.compile(_bases_cubic, dynamic=True) if USE_COMPILE else None

def _cubic(x, g0: float, n: int, h: float):
    global _cubic_compiled
    if _cubic_compiled is not None:
        try:
            return _cubic_compiled(x, g0, n, h)
        except Exception as e:          # ex.: falta de Python.h/gcc para o Triton -> cai p/ eager
            print(f"[model] torch.compile falhou ({type(e).__name__}); usando versão sem compilar")
            _cubic_compiled = None
    return _bases_cubic(x, g0, n, h)

_bases_fast = _bases

class KANLinear(nn.Module):                # camada KAN com B-splines (estilo efficient-kan)
    def __init__(self, cin, cout, grid_size=5, order=3, grid_range=(-1.0, 1.0)):
        super().__init__()
        self.cin, self.cout, self.order = cin, cout, order
        h = (grid_range[1] - grid_range[0]) / grid_size
        self.h = h
        self.g0 = grid_range[0] - order * h
        grid = torch.arange(-order, grid_size + order + 1) * h + grid_range[0]
        self.register_buffer("grid", grid.expand(cin, -1).contiguous())
        self.base_weight = nn.Parameter(torch.empty(cout, cin))
        self.spline_weight = nn.Parameter(torch.empty(cout, cin, grid_size + order))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=0.1)

    def b_splines(self, x):                # x: (N, cin) -> (N, cin, grid_size+order)
        if self.order == 3:
            return _cubic(x, self.g0, self.grid.shape[1] - 4, self.h)
        return _bases_fast(x, self.grid, self.order, self.h)

    def forward(self, x):
        base = F.linear(F.silu(x), self.base_weight)
        spl = F.linear(self.b_splines(x).flatten(1), self.spline_weight.flatten(1))
        return base + spl


class KANBlock(nn.Module):                 # tokenização -> KAN -> DwConv -> LayerNorm (+ residual)
    def __init__(self, dim, grid_size=5, grid_range=(-1.0, 1.0)):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)     # entrada da KAN ~ N(0,1): o grid precisa cobrir ~[-2, 2]
        self.kan = KANLinear(dim, dim, grid_size=grid_size, grid_range=grid_range)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)                       # B,N,C
        y = self.kan(self.norm1(t).reshape(-1, C)).reshape(B, H * W, C)
        y = self.dw(y.transpose(1, 2).reshape(B, C, H, W))
        y = self.norm2(y.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)
        return x + y


class ConvMixBlock(nn.Module):             # substituto do KANBlock nas ablações sem KAN (MLP+GELU pareado)
    def __init__(self, dim, grid_size=5, order=3):
        super().__init__()
        # KANBlock: KAN (1 + grid_size + order)·d² + norms 4d + dw 10d
        # aqui:     dw 10d + 2·d·hidden + hidden + d  -> resolve hidden p/ igualar
        n_kan = (1 + grid_size + order) * dim * dim + 14 * dim
        hidden = round((n_kan - 11 * dim) / (2 * dim + 1))
        self.f = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                               nn.Conv2d(dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, dim, 1))
    def forward(self, x):
        return x + self.f(x)


def blocks(dim, depth, use_kan, grid_size=5, grid_range=(-1.0, 1.0)):
    if use_kan:
        return nn.Sequential(*[KANBlock(dim, grid_size, grid_range) for _ in range(depth)])
    return nn.Sequential(*[ConvMixBlock(dim, grid_size) for _ in range(depth)])   # mesmo nº de params


class GlobalAttnBlock(nn.Module):
    """Self-attention global (pre-norm) + MLP sobre todos os tokens do mapa.
    No gargalo H/16 (16x16 = 256 tokens p/ entrada 256) o custo é desprezível e cada posição passa a
    enxergar a imagem inteira, que é o que falta para lesões grandes / encostando na borda.
    Posição: conv depthwise 3x3 (CPE), sem tamanho fixo de entrada.
    As projeções de saída começam em zero, então o bloco começa como identidade."""
    def __init__(self, dim, heads=8, mlp_ratio=2):
        super().__init__()
        self.pos = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))
        for lin in (self.attn.out_proj, self.mlp[-1]):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x + self.pos(x)
        t = x.flatten(2).transpose(1, 2)
        h = self.norm1(t)
        t = t + self.attn(h, h, h, need_weights=False)[0]
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class WPatchEmbed(nn.Module):              # Conv3x3 -> DWT -> concat(4 sub-bandas[, imagem]) -> 1x1 -> LayerNorm
    def __init__(self, cin, cout, use_wavelet=True, wave=WAVE, img_ch=0):
        super().__init__()
        self.use_wavelet = use_wavelet
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        if use_wavelet:
            self.dwt = DWTForward(J=1, wave=wave, mode=MODE)
            self.proj = nn.Conv2d(4 * cout + img_ch, cout, 1)
        else:
            self.down = nn.Conv2d(cout, cout, 2, stride=2)     # downsample sem wavelet
            if img_ch:
                self.fuse_img = nn.Conv2d(cout + img_ch, cout, 1)
        self.norm = nn.LayerNorm(cout)

    def forward(self, x, img=None):        # img: imagem já reduzida para a resolução de SAÍDA (pós-DWT)
        x = self.conv(x)
        if self.use_wavelet:
            ll, yh = self.dwt(x)
            h = yh[0]                                          # B,C,3,H/2,W/2
            bands = [ll, h[:, :, 0], h[:, :, 1], h[:, :, 2]]
            x = self.proj(torch.cat(bands if img is None else bands + [img], 1))
        else:
            x = self.down(x)
            if img is not None:
                x = self.fuse_img(torch.cat([x, img], 1))
        B, C, H, W = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)


class ConvIWT(nn.Module):                  # Conv 2x2 -> separa 4 sub-bandas -> IWT (dobra a resolução)
    def __init__(self, cin, cout, use_wavelet=True, wave=WAVE):
        super().__init__()
        self.use_wavelet = use_wavelet
        if use_wavelet:
            self.conv = nn.Conv2d(cin, 4 * cout, 2, padding="same")
            self.iwt = DWTInverse(wave=wave, mode=MODE)
        else:
            self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)

    def forward(self, x):
        if not self.use_wavelet:
            return self.up(x)
        ll, lh, hl, hh = torch.chunk(self.conv(x), 4, dim=1)
        return self.iwt((ll, [torch.stack([lh, hl, hh], dim=2)]))


class WKANDown(nn.Module):
    def __init__(self, cin, cout, depth, use_wavelet, use_kan, wave=WAVE, img_ch=0, **kan):
        super().__init__()
        self.embed = WPatchEmbed(cin, cout, use_wavelet, wave, img_ch)
        self.blocks = blocks(cout, depth, use_kan, **kan)
    def forward(self, x, img=None):
        return self.blocks(self.embed(x, img))


class WKANUp(nn.Module):
    def __init__(self, cin, cout, skip, depth, use_wavelet, use_kan, wave=WAVE, cga=False, **kan):
        super().__init__()
        self.up = ConvIWT(cin, cout, use_wavelet, wave)
        self.gate = CGA(skip) if cga else None
        self.fuse = nn.Conv2d(cout + skip, cout, 1)
        self.blocks = blocks(cout, depth, use_kan, **kan)
    def forward(self, x, skip):
        u = self.up(x)
        if self.gate is not None:
            skip = self.gate(skip, u)
        return self.blocks(self.fuse(torch.cat([u, skip], 1)))


class _TokenMLP(nn.Module):               # substituto do bloco Mamba (controle "Mamba-off" do MambaLiteUNet)
    def __init__(self, c, ratio=2):         # LayerNorm por pixel -> Linear -> GELU -> Linear, com residual
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, ratio * c), nn.GELU(), nn.Linear(ratio * c, c))
    def forward(self, x):
        t = x.permute(0, 2, 3, 1)
        return x + self.mlp(self.norm(t)).permute(0, 3, 1, 2)


def _dwc(c):                               # DWConv3x3 -> BN -> ReLU
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))


class CGA(nn.Module):
    """Cross-Gated Attention nos skips (MambaLiteUNet, Eqs. 5-7), versão sem Mamba.
    x = skip do encoder, g = feature do decoder já na mesma resolução. Os canais são divididos em
    `branches` pares (x_i, g_i); cada um passa por um token-MLP (h), e o portão é cruzado:
        cross_i = h_i(x) * sigmoid(DWC(g_i)) + h_i(g) * sigmoid(DWC(x_i))
    psi = sigmoid(Conv3x3(ReLU(BN(concat(cross_i))))) e a saída é psi * x (só o skip é filtrado)."""
    def __init__(self, c, branches=4):
        super().__init__()
        assert c % branches == 0, (c, branches)
        self.k, cb = branches, c // branches
        self.hx = nn.ModuleList(_TokenMLP(cb) for _ in range(branches))
        self.hg = nn.ModuleList(_TokenMLP(cb) for _ in range(branches))
        self.dx = nn.ModuleList(_dwc(cb) for _ in range(branches))
        self.dg = nn.ModuleList(_dwc(cb) for _ in range(branches))
        self.psi = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x, g):
        xs, gs = x.chunk(self.k, 1), g.chunk(self.k, 1)
        cross = []
        for i in range(self.k):
            hx, hg = self.hx[i](xs[i]), self.hg[i](gs[i])
            cross.append(hx * torch.sigmoid(self.dg[i](hg)) + hg * torch.sigmoid(self.dx[i](hx)))
        return torch.sigmoid(self.psi(torch.cat(cross, 1))) * x


class UpBlock(nn.Module):                  # ConvTranspose -> [CGA no skip] -> concat skip -> ConvBlock
    def __init__(self, cin, cout, skip, bn=False, cga=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.gate = CGA(skip) if cga else None
        self.conv = ConvBlock(cout + skip, cout, bn)
    def forward(self, x, skip):
        u = self.up(x)
        if self.gate is not None:
            skip = self.gate(skip, u)
        return self.conv(torch.cat([u, skip], 1))


class WKANUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, C=32, use_wavelet=True, use_kan=True,
                 grid_size=5, grid_range=(-1.0, 1.0), bn=False, attn_depth=0, wave=WAVE, cga=False,
                 img_pyramid=False):
        super().__init__()
        kan = dict(grid_size=grid_size, grid_range=tuple(grid_range))
        self.pool = nn.AvgPool2d(2)
        # img_pyramid: imagem reduzida I↓2^k fundida em cada nível k=1..4 do encoder (DAW-Mamba, seção 2.1).
        # Em down1/down2 ela entra depois da DWT, junto das sub-bandas, que é onde o mapa já está em H/2^k
        # (sem wavelet: depois da conv 2x2 com stride 2, seguida de uma 1x1).
        self.img_pyramid = img_pyramid
        p = in_ch if img_pyramid else 0
        self.enc1 = ConvBlock(in_ch, C, bn)                # H,    C
        self.enc2 = ConvBlock(C + p, C, bn)                # H/2,  C
        self.enc3 = ConvBlock(C + p, 2 * C, bn)            # H/4,  2C
        self.down1 = WKANDown(2 * C, 4 * C, 2, use_wavelet, use_kan, wave, p, **kan)  # H/8,  4C
        self.down2 = WKANDown(4 * C, 8 * C, 2, use_wavelet, use_kan, wave, p, **kan)  # H/16, 8C
        self.attn = (nn.Sequential(*[GlobalAttnBlock(8 * C) for _ in range(attn_depth)])
                     if attn_depth > 0 else nn.Identity())                            # contexto global
        # cga: portões nos skips H/8, H/4 e H/2; o skip de resolução cheia fica sem portão (como no artigo)
        self.up1 = WKANUp(8 * C, 4 * C, 4 * C, 1, use_wavelet, use_kan, wave, cga, **kan)  # H/8, 4C
        self.dec3 = UpBlock(4 * C, 2 * C, 2 * C, bn, cga)  # H/4
        self.dec2 = UpBlock(2 * C, C, C, bn, cga)          # H/2
        self.dec1 = UpBlock(C, C, C, bn)                   # H
        self.head = nn.Conv2d(C, out_ch, 1)                # logits (sem sigmoid)

    def forward(self, x):
        x1 = self.enc1(x)
        if self.img_pyramid:
            i1, i2, i3, i4 = (F.avg_pool2d(x, 2 ** k) for k in (1, 2, 3, 4))
            x2 = self.enc2(torch.cat([self.pool(x1), i1], 1))
            x3 = self.enc3(torch.cat([self.pool(x2), i2], 1))
            x4 = self.down1(x3, i3)
            x5 = self.attn(self.down2(x4, i4))
        else:
            x2 = self.enc2(self.pool(x1))
            x3 = self.enc3(self.pool(x2))
            x4 = self.down1(x3)
            x5 = self.attn(self.down2(x4))
        d = self.up1(x5, x4)
        d = self.dec3(d, x3)
        d = self.dec2(d, x2)
        d = self.dec1(d, x1)
        return self.head(d)


VARIANTS = {"unet": (False, False), "kanunet": (False, True),
            "wunet": (True, False), "wkanunet": (True, True)}   # (use_wavelet, use_kan)


def build_model(cfg):
    """Constrói o modelo a partir do config.json salvo pelo train.py (ou de um dict equivalente)."""
    w, k = VARIANTS[cfg["variant"]]
    g = cfg.get("grid_range", 1.0)
    return WKANUNet(3, 1, cfg.get("C", 32), use_wavelet=w, use_kan=k,
                    grid_size=cfg.get("grid_size", 5), grid_range=(-g, g),
                    bn=cfg.get("bn", False), attn_depth=cfg.get("attn", 0), wave=cfg.get("wave", WAVE),
                    cga=cfg.get("cga", False), img_pyramid=cfg.get("img_pyramid", False))