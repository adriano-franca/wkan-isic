import math
import torch, torch.nn as nn, torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse

WAVE, MODE = "db4", "periodization"   # 'periodization' mantém exatamente H/2 x W/2
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def rgb01(x):
    """Desfaz a normalização da ImageNet: tensor normalizado (B,3,H,W) -> RGB em [0, 1]."""
    m = x.new_tensor(IMNET_MEAN).view(1, 3, 1, 1); s = x.new_tensor(IMNET_STD).view(1, 3, 1, 1)
    return (x * s + m).clamp(0, 1)


def rgb_to_lab(r):
    """sRGB [0, 1] -> CIELAB (D65), escalado para ~[-1, 1]: (L/50 - 1, a/110, b/110)."""
    lin = torch.where(r <= 0.04045, r / 12.92, ((r + 0.055) / 1.055).pow(2.4))
    M = r.new_tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]])
    xyz = torch.einsum("ij,bjhw->bihw", M, lin) / r.new_tensor([0.95047, 1.0, 1.08883]).view(1, 3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-8).pow(1 / 3), 7.787 * xyz + 16 / 116)
    L, a, b = 116 * f[:, 1:2] - 16, 500 * (f[:, 0:1] - f[:, 1:2]), 200 * (f[:, 1:2] - f[:, 2:3])
    return torch.cat([L / 50 - 1, a / 110, b / 110], 1)


def rgb_to_hvi(r, eps=1e-6):
    """sRGB [0, 1] -> HVI (HVI-CIDNet, Yan et al., 2025), com k = 1 fixo (sem parâmetros):
    I = max(R,G,B), C = sin(pi*I/2), H' = C*S*cos(2*pi*h), V' = C*S*sin(2*pi*h), com h e S do HSV.
    Saída (H', V', 2I - 1), em [-1, 1]."""
    R, G, B = r[:, 0:1], r[:, 1:2], r[:, 2:3]
    mx, mn = r.max(1, keepdim=True)[0], r.min(1, keepdim=True)[0]
    d = mx - mn
    h = torch.zeros_like(mx)
    h = torch.where(mx == R, ((G - B) / (d + eps)) % 6, h)
    h = torch.where(mx == G, (B - R) / (d + eps) + 2, h)
    h = torch.where(mx == B, (R - G) / (d + eps) + 4, h)
    h = torch.where(d > eps, h / 6, torch.zeros_like(h))
    S = torch.where(mx > eps, d / (mx + eps), torch.zeros_like(mx))
    C = torch.sin(torch.pi * mx / 2)
    return torch.cat([C * S * torch.cos(2 * torch.pi * h), C * S * torch.sin(2 * torch.pi * h), 2 * mx - 1], 1)


SPACES = {"lab": rgb_to_lab, "hvi": rgb_to_hvi}
# média e desvio por canal no treino (600 imagens sorteadas com semente 0), fixos: cumprem o papel da
# normalização da ImageNet no RGB, para que a entrada tenha escala parecida nos três espaços
SPACE_STATS = {"lab": ((0.2824, 0.0952, 0.1006), (0.3131, 0.0886, 0.0932)),
               "hvi": ((0.1986, 0.0577, 0.4237), (0.1560, 0.0692, 0.3083))}


def to_space(x, space):
    """Imagem normalizada (ImageNet) -> espaço `space`, padronizado pelas estatísticas fixas do treino."""
    m, s = (x.new_tensor(v).view(1, 3, 1, 1) for v in SPACE_STATS[space])
    return (SPACES[space](rgb01(x)) - m) / s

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


class WPatchEmbed(nn.Module):              # Conv3x3 -> DWT -> concat(4 sub-bandas) -> 1x1 -> LayerNorm
    def __init__(self, cin, cout, use_wavelet=True, wave=WAVE):
        super().__init__()
        self.use_wavelet = use_wavelet
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        if use_wavelet:
            self.dwt = DWTForward(J=1, wave=wave, mode=MODE)
            self.proj = nn.Conv2d(4 * cout, cout, 1)
        else:
            self.down = nn.Conv2d(cout, cout, 2, stride=2)     # downsample sem wavelet
        self.norm = nn.LayerNorm(cout)

    def forward(self, x):
        x = self.conv(x)
        if self.use_wavelet:
            ll, yh = self.dwt(x)
            h = yh[0]                                          # B,C,3,H/2,W/2
            x = self.proj(torch.cat([ll, h[:, :, 0], h[:, :, 1], h[:, :, 2]], 1))
        else:
            x = self.down(x)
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
    def __init__(self, cin, cout, depth, use_wavelet, use_kan, wave=WAVE, **kan):
        super().__init__()
        self.embed = WPatchEmbed(cin, cout, use_wavelet, wave)
        self.blocks = blocks(cout, depth, use_kan, **kan)
    def forward(self, x):
        return self.blocks(self.embed(x))


class WKANUp(nn.Module):
    def __init__(self, cin, cout, skip, depth, use_wavelet, use_kan, wave=WAVE, cga=False, ag=False, **kan):
        super().__init__()
        self.up = ConvIWT(cin, cout, use_wavelet, wave)
        self.gate = CGA(skip) if cga else (AttnGate(skip, cout) if ag else None)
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


class AttnGate(nn.Module):
    """Attention gate aditivo (Attention U-Net, Oktay et al., 2018) num skip. x = skip do encoder,
    g = feature do decoder já na resolução do skip (saída do up). alpha = sigmoid(psi(ReLU(Wx x + Wg g))),
    um mapa espacial 1 canal, e a saída é alpha * x."""
    def __init__(self, cx, cg):
        super().__init__()
        ci = max(cx // 2, 8)
        self.wx = nn.Conv2d(cx, ci, 1, bias=False)
        self.wg = nn.Conv2d(cg, ci, 1)
        self.psi = nn.Conv2d(ci, 1, 1)

    def forward(self, x, g):
        return torch.sigmoid(self.psi(F.relu(self.wx(x) + self.wg(g)))) * x


class UpBlock(nn.Module):                  # ConvTranspose (ou ConvIWT) -> [CGA no skip] -> concat skip [+ guia] -> ConvBlock
    def __init__(self, cin, cout, skip, bn=False, cga=False, iwt=False, wave=WAVE, guide=False, ag=False):
        super().__init__()
        self.up = ConvIWT(cin, cout, True, wave) if iwt else nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.gate = CGA(skip) if cga else (AttnGate(skip, cout) if ag else None)
        self.conv = ConvBlock(cout + skip + int(guide), cout, bn)     # guide: +1 canal (máscara do nível anterior)
    def forward(self, x, skip, g=None):
        u = self.up(x)
        if self.gate is not None:
            skip = self.gate(skip, u)
        if g is None:
            return self.conv(torch.cat([u, skip], 1))
        g = F.interpolate(torch.sigmoid(g), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([u, skip, g], 1))


class DWTDetail(nn.Module):
    """Ramo paralelo a uma descida: DWT -> concat(LH, HL, HH) -> 1x1. A projeção começa em zero, então
    no início do treino a descida original (pré-treinada) fica intacta."""
    def __init__(self, cin, cout, wave=WAVE):
        super().__init__()
        self.dwt = DWTForward(J=1, wave=wave, mode=MODE)
        self.proj = nn.Conv2d(3 * cin, cout, 1, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        return self.proj(self.dwt(x)[1][0].flatten(1, 2))      # B,C,3,H/2,W/2 -> B,3C,H/2,W/2


class ResNet18Encoder(nn.Module):
    """ResNet-18/34 até o layer3 no lugar de enc2, enc3, down1 e down2. Devolve os mapas em
    H/2 (64 canais), H/4 (64), H/8 (128) e H/16 (256), iguais nas duas profundidades.
    Espera entrada com a normalização da ImageNet."""
    def __init__(self, arch="resnet18"):
        super().__init__()
        import torchvision.models as tvm
        self.arch = arch
        r = getattr(tvm, arch)(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = r.conv1, r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.dwt = None

    def add_dwt(self, wave=WAVE):              # detalhes da DWT somados às 4 descidas (conv1, maxpool, layer2, layer3)
        self.dwt = nn.ModuleList(DWTDetail(a, b, wave) for a, b in ((3, 64), (64, 64), (64, 128), (128, 256)))

    def load_imagenet(self):
        import torchvision.models as tvm
        weights = {"resnet18": tvm.ResNet18_Weights, "resnet34": tvm.ResNet34_Weights}[self.arch]
        sd = weights.IMAGENET1K_V1.get_state_dict(progress=False)
        res = self.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("layer4", "fc"))}, strict=False)
        assert not res.unexpected_keys and all(k.startswith("dwt.") for k in res.missing_keys), res

    def forward(self, x):
        if self.dwt is not None:
            x2 = self.relu(self.bn1(self.conv1(x)) + self.dwt[0](x))
            x3 = self.layer1(self.maxpool(x2) + self.dwt[1](x2))
            x4 = self.layer2[1](self.layer2[0](x3) + self.dwt[2](x3))    # a descida é o 1º bloco do layer
            return x2, x3, x4, self.layer3[1](self.layer3[0](x4) + self.dwt[3](x4))
        x2 = self.relu(self.bn1(self.conv1(x)))
        x3 = self.layer1(self.maxpool(x2))
        x4 = self.layer2(x3)
        return x2, x3, x4, self.layer3(x4)


class TimmEncoder(nn.Module):
    """Encoder genérico do timm (features_only): pega as features de stride 2, 4, 8 e 16 e projeta cada uma
    com uma conv 1x1 para os canais que o decoder espera (64, 64, 128, 256). Pesos pré-treinados só em
    load_imagenet() (início do treino); construir o modelo para carregar um checkpoint não baixa nada."""
    OUT = (64, 64, 128, 256)

    def __init__(self, name):
        super().__init__()
        import timm
        self.name = name
        probe = timm.create_model(name, features_only=True, pretrained=False)
        red = probe.feature_info.reduction()
        self.idx = tuple(red.index(r) for r in (2, 4, 8, 16))
        self.body = self._trim(timm.create_model(name, features_only=True, pretrained=False, out_indices=self.idx))
        self.proj = nn.ModuleList(nn.Conv2d(c, o, 1) for c, o in zip(self.body.feature_info.channels(), self.OUT))

    @staticmethod
    def _trim(body):
        """EfficientNet & cia. (EfficientNetFeatures) executam todos os estágios mesmo sem devolvê-los: corta
        os blocos depois do último estágio usado (aqui, os de stride 32)."""
        if hasattr(body, "_stage_out_idx") and hasattr(body, "blocks"):
            body.blocks = body.blocks[:max(body._stage_out_idx)]
        return body

    def load_imagenet(self):
        import timm
        pre = self._trim(timm.create_model(self.name, features_only=True, pretrained=True, out_indices=self.idx))
        self.body.load_state_dict(pre.state_dict())                                  # strict

    def forward(self, x):
        return tuple(p(f) for p, f in zip(self.proj, self.body(x)))


def make_encoder(encoder):
    if encoder in ("resnet18", "resnet34"):
        return ResNet18Encoder(encoder)
    if encoder.startswith("timm:"):
        return TimmEncoder(encoder[5:])
    raise ValueError(f"encoder desconhecido: {encoder}")


class WKANUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, C=32, use_wavelet=True, use_kan=True,
                 grid_size=5, grid_range=(-1.0, 1.0), bn=False, attn_depth=0, wave=WAVE, cga=False,
                 encoder="conv", enc_dwt=False, dec_iwt=False, deep_sup=False, ds_guide=False, lab_enc1=False,
                 attn_gates=False, rev_attn=False, dwt_space="rgb"):
        super().__init__()
        self.lab_enc1 = lab_enc1                           # entrada de 6 canais: RGB + Lab só no enc1
        assert dwt_space in ("rgb", *SPACES), dwt_space
        assert dwt_space == "rgb" or encoder == "conv", "dwt_space só com o encoder convolucional"
        self.dwt_space = dwt_space                         # espaço de cor da imagem de entrada (rgb = original)
        assert not ds_guide or deep_sup, "ds_guide exige deep_sup"
        self.deep_sup, self.ds_guide = deep_sup, ds_guide
        assert not (cga and attn_gates), "cga e attn_gates usam o mesmo lugar (skips)"
        assert not (rev_attn and deep_sup), "rev_attn já tem a sua supervisão profunda"
        self.rev_attn = rev_attn
        assert not enc_dwt or encoder in ("resnet18", "resnet34"), "enc_dwt exige encoder resnet18/34"
        kan = dict(grid_size=grid_size, grid_range=tuple(grid_range))
        self.pool = nn.AvgPool2d(2)
        self.enc1 = ConvBlock(in_ch + 3 * lab_enc1, C, bn) # H,    C
        self.encoder, c2 = encoder, C                      # c2: canais do skip em H/2
        if encoder != "conv":                              # a wavelet fica só na IWT do up1
            assert C == 32 and in_ch == 3, f"{encoder} exige C=32 e entrada RGB"
            self.backbone, c2 = make_encoder(encoder), 64
        else:
            self.enc2 = ConvBlock(C, C, bn)                # H/2,  C
            self.enc3 = ConvBlock(C, 2 * C, bn)            # H/4,  2C
            self.down1 = WKANDown(2 * C, 4 * C, 2, use_wavelet, use_kan, wave, **kan)  # H/8,  4C
            self.down2 = WKANDown(4 * C, 8 * C, 2, use_wavelet, use_kan, wave, **kan)  # H/16, 8C
        self.attn = (nn.Sequential(*[GlobalAttnBlock(8 * C) for _ in range(attn_depth)])
                     if attn_depth > 0 else nn.Identity())                            # contexto global
        # cga: portões nos skips H/8, H/4 e H/2; o skip de resolução cheia fica sem portão (como no artigo)
        # attn_gates: attention gates (Oktay) nos mesmos skips da CGA
        self.up1 = WKANUp(8 * C, 4 * C, 4 * C, 1, use_wavelet, use_kan, wave, cga, attn_gates, **kan)  # H/8, 4C
        self.dec3 = UpBlock(4 * C, 2 * C, 2 * C, bn, cga, dec_iwt, wave, ds_guide, attn_gates)  # H/4
        self.dec2 = UpBlock(2 * C, C, c2, bn, cga, dec_iwt, wave, ds_guide, attn_gates)         # H/2
        self.dec1 = UpBlock(C, C, C, bn, False, dec_iwt, wave, ds_guide)            # H
        self.head = nn.Conv2d(C, out_ch, 1)                # logits (sem sigmoid)
        if enc_dwt:                                        # por último, p/ não mudar a init do resto da rede
            self.backbone.add_dwt(wave)
        if deep_sup:                                       # cabeças auxiliares nas saídas de up1, dec3 e dec2
            self.aux = nn.ModuleList([nn.Conv2d(4 * C, out_ch, 1),     # H/8
                                      nn.Conv2d(2 * C, out_ch, 1),     # H/4
                                      nn.Conv2d(C, out_ch, 1)])        # H/2
        if rev_attn:   # atenção reversa (PraNet): mapa grosseiro em H/8, refinado por resíduos em H/4, H/2 e H
            self.ra_coarse = nn.Conv2d(4 * C, out_ch, 1)
            rb = lambda c, last=True: nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
                                                    *([nn.Conv2d(c, out_ch, 1)] if last else []))
            self.ra = nn.ModuleList([rb(2 * C), rb(C), rb(C, last=False)])   # no nível H o 1x1 final é o head

    def forward(self, x):
        if self.dwt_space != "rgb":                        # imagem convertida antes de toda a rede (sem parâmetros)
            x = torch.cat([to_space(x[:, :3], self.dwt_space), x[:, 3:]], 1)
        x1 = self.enc1(x)
        if self.lab_enc1:                                  # o resto da rede vê só o RGB
            x = x[:, :3]
        if self.encoder != "conv":
            x2, x3, x4, x5 = self.backbone(x)
        else:
            x2 = self.enc2(self.pool(x1))
            x3 = self.enc3(self.pool(x2))
            x4 = self.down1(x3)
            x5 = self.down2(x4)
        x5 = self.attn(x5)
        if self.rev_attn:
            return self._forward_ra(x5, x4, x3, x2, x1)
        if not self.deep_sup:
            d = self.up1(x5, x4)
            d = self.dec3(d, x3)
            d = self.dec2(d, x2)
            d = self.dec1(d, x1)
            return self.head(d)
        # supervisão profunda: logits auxiliares em H/8, H/4 e H/2; com ds_guide cada um guia o nível seguinte
        aux = lambda i, d: self.aux[i](d) if (self.training or self.ds_guide) else None
        guide = lambda a: a if self.ds_guide else None
        d = self.up1(x5, x4);                 a8 = aux(0, d)
        d = self.dec3(d, x3, guide(a8));      a4 = aux(1, d)
        d = self.dec2(d, x2, guide(a4));      a2 = aux(2, d)
        d = self.dec1(d, x1, guide(a2))
        out = self.head(d)
        return [out, a2, a4, a8] if self.training else out       # avaliação: só o logit principal

    def _forward_ra(self, x5, x4, x3, x2, x1):
        """Atenção reversa: em cada nível, p = up(p_anterior) + R(d * (1 - sigmoid(up(p_anterior)))). O peso
        1 - sigmoid destaca o que o mapa anterior ainda não marcou com confiança (fundo e borda)."""
        up = lambda p, ref: F.interpolate(p, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d = self.up1(x5, x4);  p8 = self.ra_coarse(d)
        d = self.dec3(d, x3);  q = up(p8, d); p4 = q + self.ra[0](d * (1 - torch.sigmoid(q)))
        d = self.dec2(d, x2);  q = up(p4, d); p2 = q + self.ra[1](d * (1 - torch.sigmoid(q)))
        d = self.dec1(d, x1);  q = up(p2, d); out = q + self.head(self.ra[2](d * (1 - torch.sigmoid(q))))
        return [out, p2, p4, p8] if self.training else out


VARIANTS = {"unet": (False, False), "kanunet": (False, True),
            "wunet": (True, False), "wkanunet": (True, True)}   # (use_wavelet, use_kan)


def build_model(cfg, init=False):
    """Constrói o modelo a partir do config.json salvo pelo train.py (ou de um dict equivalente).
    init=True (início do treino): carrega os pesos da ImageNet no encoder, se a config pedir."""
    w, k = VARIANTS[cfg["variant"]]
    g = cfg.get("grid_range", 1.0)
    m = WKANUNet(3, 1, cfg.get("C", 32), use_wavelet=w, use_kan=k,
                 grid_size=cfg.get("grid_size", 5), grid_range=(-g, g),
                 bn=cfg.get("bn", False), attn_depth=cfg.get("attn", 0), wave=cfg.get("wave", WAVE),
                 cga=cfg.get("cga", False), encoder=cfg.get("encoder", "conv"),
                 enc_dwt=cfg.get("enc_dwt", False), dec_iwt=cfg.get("dec_iwt", False),
                 deep_sup=cfg.get("deep_sup", False), ds_guide=cfg.get("ds_guide", False),
                 lab_enc1=cfg.get("lab_enc1", False), attn_gates=cfg.get("attn_gates", False),
                 rev_attn=cfg.get("rev_attn", False), dwt_space=cfg.get("dwt_space", "rgb"))
    if init and m.encoder != "conv" and not cfg.get("no_pretrained", False):
        m.backbone.load_imagenet()
        print(f"encoder {m.encoder}: pesos da ImageNet carregados")
    return m
