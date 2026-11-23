import math
import torch, torch.nn as nn, torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse

WAVE, MODE = "db4", "periodization"   # 'periodization' mantém exatamente H/2 x W/2


class ConvBlock(nn.Sequential):            # Conv3x3-ReLU-Conv3x3-ReLU (como no artigo)
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class KANLinear(nn.Module):                # camada KAN com B-splines (estilo efficient-kan)
    def __init__(self, cin, cout, grid_size=5, order=3, grid_range=(-1.0, 1.0)):
        super().__init__()
        self.cin, self.cout, self.order = cin, cout, order
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-order, grid_size + order + 1) * h + grid_range[0]
        self.register_buffer("grid", grid.expand(cin, -1).contiguous())
        self.base_weight = nn.Parameter(torch.empty(cout, cin))
        self.spline_weight = nn.Parameter(torch.empty(cout, cin, grid_size + order))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=0.1)

    def b_splines(self, x):                # x: (N, cin) -> (N, cin, grid_size+order)
        g, x = self.grid, x.unsqueeze(-1)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.order + 1):
            b = (x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * b[:, :, :-1] \
              + (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * b[:, :, 1:]
        return b

    def forward(self, x):
        base = F.linear(F.silu(x), self.base_weight)
        spl = F.linear(self.b_splines(x).flatten(1), self.spline_weight.flatten(1))
        return base + spl


class KANBlock(nn.Module):                 # tokenização -> KAN -> DwConv -> LayerNorm (+ residual)
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)     # mantém a entrada da KAN perto do range do grid
        self.kan = KANLinear(dim, dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)                       # B,N,C
        y = self.kan(self.norm1(t).reshape(-1, C)).reshape(B, H * W, C)
        y = self.dw(y.transpose(1, 2).reshape(B, C, H, W))
        y = self.norm2(y.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)
        return x + y


class ConvMixBlock(nn.Module):             # substituto do KANBlock nas ablações sem KAN
    def __init__(self, dim):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                               nn.Conv2d(dim, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 1))
    def forward(self, x):
        return x + self.f(x)


def blocks(dim, depth, use_kan):
    return nn.Sequential(*[(KANBlock if use_kan else ConvMixBlock)(dim) for _ in range(depth)])


class WPatchEmbed(nn.Module):              # Conv3x3 -> DWT -> concat(4 sub-bandas) -> 1x1 -> LayerNorm
    def __init__(self, cin, cout, use_wavelet=True):
        super().__init__()
        self.use_wavelet = use_wavelet
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        if use_wavelet:
            self.dwt = DWTForward(J=1, wave=WAVE, mode=MODE)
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
    def __init__(self, cin, cout, use_wavelet=True):
        super().__init__()
        self.use_wavelet = use_wavelet
        if use_wavelet:
            self.conv = nn.Conv2d(cin, 4 * cout, 2, padding="same")
            self.iwt = DWTInverse(wave=WAVE, mode=MODE)
        else:
            self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)

    def forward(self, x):
        if not self.use_wavelet:
            return self.up(x)
        ll, lh, hl, hh = torch.chunk(self.conv(x), 4, dim=1)
        return self.iwt((ll, [torch.stack([lh, hl, hh], dim=2)]))


class WKANDown(nn.Module):
    def __init__(self, cin, cout, depth, use_wavelet, use_kan):
        super().__init__()
        self.embed = WPatchEmbed(cin, cout, use_wavelet)
        self.blocks = blocks(cout, depth, use_kan)
    def forward(self, x):
        return self.blocks(self.embed(x))


class WKANUp(nn.Module):
    def __init__(self, cin, cout, skip, depth, use_wavelet, use_kan):
        super().__init__()
        self.up = ConvIWT(cin, cout, use_wavelet)
        self.fuse = nn.Conv2d(cout + skip, cout, 1)
        self.blocks = blocks(cout, depth, use_kan)
    def forward(self, x, skip):
        return self.blocks(self.fuse(torch.cat([self.up(x), skip], 1)))


class UpBlock(nn.Module):                  # ConvTranspose -> concat skip -> ConvBlock
    def __init__(self, cin, cout, skip):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.conv = ConvBlock(cout + skip, cout)
    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], 1))


class WKANUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, C=32, use_wavelet=True, use_kan=True):
        super().__init__()
        self.pool = nn.AvgPool2d(2)
        self.enc1 = ConvBlock(in_ch, C)                # H,    C
        self.enc2 = ConvBlock(C, C)                    # H/2,  C
        self.enc3 = ConvBlock(C, 2 * C)                # H/4,  2C
        self.down1 = WKANDown(2 * C, 4 * C, 2, use_wavelet, use_kan)     # H/8,  4C
        self.down2 = WKANDown(4 * C, 8 * C, 2, use_wavelet, use_kan)     # H/16, 8C
        self.up1 = WKANUp(8 * C, 4 * C, 4 * C, 1, use_wavelet, use_kan)  # H/8,  4C
        self.dec3 = UpBlock(4 * C, 2 * C, 2 * C)       # H/4
        self.dec2 = UpBlock(2 * C, C, C)               # H/2
        self.dec1 = UpBlock(C, C, C)                   # H
        self.head = nn.Conv2d(C, out_ch, 1)            # logits (sem sigmoid)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.down1(x3)
        x5 = self.down2(x4)
        d = self.up1(x5, x4)
        d = self.dec3(d, x3)
        d = self.dec2(d, x2)
        d = self.dec1(d, x1)
        return self.head(d)