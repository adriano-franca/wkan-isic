import torch
from pytorch_wavelets import DWTForward, DWTInverse
from model import WKANUNet

x = torch.randn(2, 8, 64, 64)
yl, yh = DWTForward(J=1, wave="db4", mode="periodization")(x)
print("DWT:", yl.shape, yh[0].shape)            # esperado: [2,8,32,32] e [2,8,3,32,32]
r = DWTInverse(wave="db4", mode="periodization")((yl, yh))
print("IWT:", r.shape, "erro max:", (r - x).abs().max().item())   # esperado: ~1e-6

m = WKANUNet(in_ch=3, out_ch=1, C=32)
print("params (M):", sum(p.numel() for p in m.parameters()) / 1e6)
print("saída:", m(torch.randn(2, 3, 256, 256)).shape)             # esperado: [2,1,256,256]