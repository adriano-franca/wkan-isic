import torch
from model import KANLinear

l = KANLinear(8, 8).cuda()
x = torch.randn(64, 8, device="cuda")
g, xx = l.grid, x.unsqueeze(-1)
b = ((xx >= g[:, :-1]) & (xx < g[:, 1:])).to(xx.dtype)
for k in range(1, 4):
    b = (xx - g[:, :-(k+1)]) / (g[:, k:-1] - g[:, :-(k+1)]) * b[:, :, :-1] \
      + (g[:, k+1:] - xx) / (g[:, k+1:] - g[:, 1:-k]) * b[:, :, 1:]
print("diferença máx:", (b - l.b_splines(x)).abs().max().item())   # esperado: ~1e-7